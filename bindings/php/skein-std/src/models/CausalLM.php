<?php
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use Skein\safetensors\Weights;
use function Skein\{cast, matmul, permute_dims, take, reshape, silu};

/**
 * A decoder-only language model built by hand from its weights: the base of the architectures in this package. A model is a recipe: `decoder()` returns the Graph that runs T new
 * tokens through the network (T symbolic: a chunk of the prompt, or one token when decoding), with the key/value caches and recurrent states as graph inputs and their new values as
 * graph outputs (named "out.<state>"), so that the same graph serves every position: the states have their final size (the caches their full length).
 *
 * Graph inputs: `tokens` (Int64 [T]) or, with `embedInGraph: false`, `embeds` ([1, T, hidden], rows as embed() returns them); `position` (Int64 [1]: the position of the first);
 * one input per entry of stateSpec(). Graph outputs, of the last token: `logits` (Float32 [1, vocab]), `next` (Int64 [1]: the greedy token), with $sampleK > 0 also `top.values`
 * (Float32 [1, K]) and `top.indices` (Int64 [1, K]): the K highest logits and their tokens, chosen on the device so that sampling needs only those few numbers; and "out.<state>"
 * for every state. The outputs have the same shapes for every T, so a chunk and a decoding step write into the same tensors.
 */
abstract class CausalLM
{
    /** @var array<string, mixed> the text configuration of config.json */
    public readonly array $config;

    /** the dtype of the key/value caches: the compute dtype unless the model's definition has another (GGUF files: Float16, as llama.cpp keeps them) */
    public readonly DType $cacheDtype;

    /** the key/value caches by "heads" ([1, Hk, MAX, D]) or by "positions" ([1, MAX, Hk, D], llama.cpp's: GGUF models): a layout of the state, attention_kv's cacheLayout */
    public string $cacheLayout = 'heads';

    /** the shape of one layer's key or value cache in the model's layout */
    protected function cacheShape(int $hk, int $maxLen, int $d): array
    {
        return $this->cacheLayout === 'positions' ? [1, $maxLen, $hk, $d] : [1, $hk, $maxLen, $d];
    }

    private ?\WeakMap $quantised = null;

    /**
     * forward() with the repeated layers as one loop (Skein\scan over the layers' weights stacked [layers, ...]): the same meaning; a backend that claims
     * the scan (pjrt) compiles one layer instead of every one, forward and backward (the 1B LoRA compiles in a third of the time). Off by default: each
     * iteration's kernels are launched one by one (XLA 0.12 puts a loop with dynamic slices into a CUDA graph only with CUDA 12.9 drivers), so a step
     * runs 11-20 % slower here (plugins/pjrt/NOTES.md, round 23). It is the development mode: with XLA's autotune cache (on by default) a changed
     * model compiles in seconds. Without it, Parameters are still stacked (one AdamW update per kind of weight).
     */
    public bool $scanLayers = false;

    /** activation checkpointing in forward(): the layers as a scan that keeps only each layer's input for the backward pass and computes the rest again (less memory, about a third more work); it implies the scan */
    public bool $checkpointLayers = false;

    /**
     * packed training sequences with document boundaries (Skein\data\Loader with documents: true): forward() takes the inputs `segments` (the document of
     * each token) and `positions` (its position in that document, Int64, the shape of `tokens`); a token attends only to the earlier tokens of its own
     * document and its rotary position restarts with each document. Llama's forward() has it; other models refuse it.
     */
    public bool $documentMask = false;

    /** inside the scan's body: the row of a stacked tensor (Skein\scan's $row); null outside */
    protected ?\Closure $row = null;

    /** @var array<string, Tensor|Expression> the stacked weights, by "name|dtype" */
    private array $stacks = [];

    /**
     * Module-level names for debugging (Graph::withTaps(), Graph::findNonFinite()'s "module"): $x labelled "layer.<l>.<what>" (attn_norm, q, k, v,
     * attention, attn, mlp_norm, mlp, out), "embed", "norm", "logits". The body of a scan over the layers (layer -1) has no labels.
     */
    protected function label(Tensor|Expression $x, int $l, string $what): Tensor|Expression
    {
        return $l >= 0 ? \Skein\tap($x, "layer.$l.$what") : $x;
    }

    /** a weight name of the layer the scan's body stands for ("layers.*.") as one layer's (layer 0: what every layer has) */
    protected function real(string $name): string
    {
        return str_replace('layers.*.', 'layers.0.', $name);
    }

    /** the weights of every layer as one [layers, ...] tensor (Weights::stacked: copied once), by the name of a layer's with "layers.*." */
    protected function stackedWeight(string $name, DType $dtype, int $layers): Tensor|Expression
    {
        return $this->stacks["$name|{$dtype->name}"] ??= $this->weights->stacked(array_map(fn($l) => str_replace('layers.*.', "layers.$l.", $name), range(0, $layers - 1)), $dtype);
    }

    /**
     * @param string $numerics "auto": chosen by the context's priority (resolvedNumerics()); "exact": a product with a block-quantised weight multiplies the dequantised weight by the activation as it is; "llama.cpp":
     *        the activation is quantised to Q8_1 first (Skein\quantize()) where llama.cpp's integer products do that and their arithmetic is the product of
     *        the two dequantised operands: weights in Q8_0, Q4_K, Q5_K and Q6_K (ggml-cuda's MMVQ for every batch; its MMQ, for more than 8 rows, sums
     *        the activation's unquantised values for the minimums of Q4_K and Q5_K: a backend runs those as the definition says, not as MMQ). Q4_0, Q4_1,
     *        Q5_0 and Q5_1 keep the float activation: llama.cpp folds their offsets with the float sum of the activation, which is no product of
     *        dequantised operands. Dense weights (F32, F16, BF16) keep it too, as in llama.cpp.
     */
    public function __construct(public readonly Weights $weights, array $config, public readonly DType $dtype = DType::Float32, protected string $prefix = 'model.', ?DType $cacheDtype = null,
        string $numerics = 'exact')
    {
        $this->config = $config;
        $this->cacheDtype = $cacheDtype ?? $dtype;
        if ($numerics !== 'exact' && $numerics !== 'llama.cpp' && $numerics !== 'auto') throw new \ValueError("numerics must be 'exact', 'llama.cpp' or 'auto', not '$numerics'");
        $this->numerics = $numerics;
        $this->settings = new Settings();
    }

    /** "exact", "llama.cpp", or "auto": chosen by the context's priority for the device (resolvedNumerics(); a Generator resolves it for its device) */
    public protected(set) string $numerics;

    /** the shared settings (config()); copies of the model share them */
    private Settings $settings;

    /** the keys of config() that are a graph's (Graph::config()) */
    private const GRAPH_KEYS = ['batching', 'max_batch', 'max_batch_tokens', 'priority', 'matmul_precision', 'deterministic', 'fused_kernels', 'stages'];

    /**
     * The model's shared settings: whoever holds the model configures it, and every Generator of it (with every fiber that generates through them)
     * runs under them. $settings: an array or a Context (a bundle of settings): the keys of Graph::config() (batching, max_batch, max_batch_tokens,
     * priority, matmul_precision, deterministic, fused_kernels, stages: a pipeline stage's own limits), and 'slots' (the sequences a Generator serves
     * at once: an int, or 'auto': as many as fit next to the weights; null: one sequence, no pools) and 'numerics' ('exact', 'llama.cpp', 'auto';
     * see the constructor). A null value unsets a key. A change applies from the next batch of the model's Generators: calls in flight finish under
     * the old settings; a new precision compiles its plan at the next run, new numerics make the step graph again, and a new number of slots takes
     * effect when no sequence holds one (the pools are then made again). Returns the resolved settings (with no argument: only that), which config()
     * takes back.
     */
    public function config(array|\Skein\Context|null $settings = null): array
    {
        if ($settings instanceof \Skein\Context) {
            (new Graph(['y' => \Skein\neg(new Input('x', DType::Float32, [1]))]))->config($settings);   // (what a Context may bring: validated there)
            $settings = $settings->toArray();
        }
        if ($settings) {
            $graph = [];
            foreach ($settings as $k => $v) {
                if ($k === 'numerics') {
                    if ($v !== null && $v !== 'exact' && $v !== 'llama.cpp' && $v !== 'auto') throw new \ValueError("numerics must be 'exact', 'llama.cpp' or 'auto', not " . json_encode($v));
                } elseif ($k === 'slots') {
                    if ($v !== null && $v !== 'auto' && !(is_int($v) && $v >= 0)) throw new \ValueError("slots is a number of sequences, or 'auto', not " . json_encode($v));
                } elseif (in_array($k, self::GRAPH_KEYS, true)) {
                    $graph[$k] = $v;
                } else {
                    throw new \ValueError("config(): no setting '$k' (" . implode(', ', self::GRAPH_KEYS) . ', slots, numerics)');
                }
            }
            $this->resolveGraphSettings($graph);   // (validated before anything changes)
            foreach ($settings as $k => $v) {
                if ($k === 'stages' && is_array($v)) {
                    foreach ($v as $sel => $st) foreach ((array)$st as $sk => $sv) {
                        if ($sv === null) unset($this->settings->values['stages'][$sel][$sk]); else $this->settings->values['stages'][$sel][$sk] = $sv;
                        if (empty($this->settings->values['stages'][$sel])) unset($this->settings->values['stages'][$sel]);
                    }
                } elseif ($v === null) {
                    unset($this->settings->values[$k]);
                } else {
                    $this->settings->values[$k] = $v;
                }
                if ($k === 'numerics') $this->numerics = $v ?? 'exact';
            }
            $this->settings->version++;
        }
        return $this->resolveGraphSettings($this->graphSettings()) + ['slots' => $this->settings->values['slots'] ?? null, 'numerics' => $this->numerics];
    }

    /** the settings of config() that are a graph's, as they are set (Graph::config() takes them) */
    public function graphSettings(): array
    {
        return array_intersect_key($this->settings->values, array_flip(self::GRAPH_KEYS));
    }

    /** a setting of config() as it is set (null: not set) */
    public function setting(string $key): mixed
    {
        return $this->settings->values[$key] ?? null;
    }

    /** the version of the settings (a Generator applies them again when it changes) */
    public function settingsVersion(): int
    {
        return $this->settings->version;
    }

    private function resolveGraphSettings(array $graph): array
    {
        return (new Graph(['y' => \Skein\neg(new Input('x', DType::Float32, [1]))]))->config($graph);
    }

    /**
     * The numerics "auto" means on a device: under the priority 'fastest' what is faster there, llama.cpp's numerics on ggml-cuda and ggml-cpu (their
     * integer products take the quantised activation) and exact elsewhere (ggml-vulkan and ggml-metal multiply float activations; onnxruntime, XLA and
     * the reference would only quantise as extra work; an unknown device: exact); under 'balanced' and 'accurate' the exact definition. $priority
     * null: the default Context's (default 'fastest').
     */
    public function resolvedNumerics(?string $device = null, ?string $priority = null): string
    {
        if ($this->numerics !== 'auto') return $this->numerics;
        $priority ??= \Skein\Context::default()->toArray()['priority'] ?? 'fastest';
        if ($priority !== 'fastest' || !$this->weights instanceof \Skein\gguf\Weights || $device === null) return 'exact';
        return str_starts_with($device, 'ggml-cuda') || str_starts_with($device, 'ggml-cpu') ? 'llama.cpp' : 'exact';
    }

    /** a graph of this model with what describes it as metadata (Graph::stats(), placement()): the model type, the dtype, the resolved numerics */
    protected function describe(Graph $g): Graph
    {
        return $g->withMetadata(['model_type' => (string)($this->config['model_type'] ?? static::class), 'dtype' => $this->dtype->name,
            'numerics' => $this->numerics === 'auto' ? $this->resolvedNumerics() : $this->numerics]);
    }

    /** this model with its numerics set (a copy: the weights are shared) */
    public function withNumerics(string $numerics): static
    {
        if ($numerics !== 'exact' && $numerics !== 'llama.cpp' && $numerics !== 'auto') throw new \ValueError("numerics must be 'exact', 'llama.cpp' or 'auto', not '$numerics'");
        $c = clone $this;
        $c->numerics = $numerics;
        $c->quantised = null;
        return $c;
    }

    /** the activation x of a product with the weight $name as the model's numerics have it (see the constructor) */
    protected function act(Tensor|Expression $x, string $name): Tensor|Expression
    {
        if (($this->numerics === 'auto' ? $this->resolvedNumerics() : $this->numerics) !== 'llama.cpp' || !in_array($this->weights->quantFormat($this->real($name)), ['q8_0', 'q4_k', 'q5_k', 'q6_k'], true) || !is_object($x)) return $x;
        $this->quantised ??= new \WeakMap();   // (one quantisation of an activation that several products read: q, k and v; gate and up)
        return $this->quantised[$x] ??= cast(\Skein\quantize($this->dtype === DType::Float32 ? $x : cast($x, DType::Float32)), $this->dtype);
    }

    /** new keys or values in the dtype of the caches (as they are when it is the compute dtype) */
    protected function toCache(Expression $x): Expression
    {
        return $this->cacheDtype === $this->dtype ? $x : cast($x, $this->cacheDtype);
    }

    public function vocabSize(): int
    {
        return (int)$this->config['vocab_size'];
    }

    public function hiddenSize(): int
    {
        return (int)$this->config['hidden_size'];
    }

    /** @return array<string, array{DType, list<int>}> the state tensors a step takes and returns: name => [dtype, shape] */
    abstract public function stateSpec(int $maxLen): array;

    /**
     * The states that a step writes over the memory it read them from (the key/value caches: attention_kv updates them in place where the backend can): the other states are written
     * to a second set of tensors, so that the new state does not overwrite the old one while it is read.
     *
     * @return list<string>
     */
    public function inPlaceStates(): array
    {
        return array_values(array_filter(array_keys($this->stateSpec(1)), fn($n) => $n[0] === 'k' && $n[1] === '.' || $n[0] === 'v' && $n[1] === '.'));
    }

    /**
     * The model over T new tokens at `position` (T symbolic: 1 .. maxLen): one graph for the prompt, taken in chunks, and for decoding one token at a time.
     * Inputs: `tokens` Int64 [T] (or, $embedInGraph false, `embeds` [1, T, hidden]: the rows looked up on the host), `position` Int64 [1], the states of
     * stateSpec($maxLen). Outputs: `logits` Float32 [1, vocab] and `next` Int64 [1] of the last token, `top.values` and `top.indices` [1, $sampleK] with
     * $sampleK > 0, and `out.<state>`, the states after the T tokens. Backends with static shapes compile it per T (Generator asks for few: the chunk,
     * its powers of two, 1); the others once.
     *
     * $slots > 0: the batch form over slot pools (Generator's option slots): `tokens` Int64 [batch, T] (or `embeds` [batch, T, hidden]), `positions`
     * Int64 [batch] (each row's position), `slots` Int64 [batch] (each row's slot, distinct), and every state a pool of $slots rows (stateSpec() with
     * $slots as its leading dimension); row b reads and writes the states in slot slots[b]. `logits` [batch, vocab], `next` [batch], `top.*` [batch, K].
     * Concurrent runs coalesce into one batch (dynamic batching) when they bind the same pools.
     */
    abstract public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph;

    /**
     * The graph of $t tokens from the start with the logits of every one (training, scoring): input `tokens` (Int64 [t]); outputs `logits` (Float32 [t, vocab]) and `next`.
     * No caches: the tokens attend to each other with attention()'s causal mask (the same attention as the step graph's attention_kv), recurrent states start at zero.
     * $batch > 0: that many sequences, `tokens` [batch, t], `logits` [batch, t, vocab] (Llama's; data-parallel training shards the batch).
     */
    public function forward(int $t, int $batch = 0): Graph
    {
        throw new \LogicException(static::class . ' has no forward()');
    }

    /** zeroed state tensors for a context of $maxLen tokens (host memory; move them with ->to($device)) */
    public function newState(int $maxLen, ?array $spec = null): array
    {
        $out = [];
        foreach ($spec ?? $this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            $out[$name] = (new Buffer(max(1, (int)array_product($shape)) * $dt->byteSize()))->view($dt, $shape);
        }
        return $out;
    }

    /** the embedding of one token id as a [1, 1, hidden] tensor in the compute dtype (the row is read from the file; nothing else of the table is touched) */
    public function embed(int $token): Tensor
    {
        $row = $this->weights->row($this->embeddingName(), $token);
        return cast(reshape($row, [1, 1, $this->hiddenSize()]), $this->dtype)->compute();
    }

    abstract protected function embeddingName(): string;

    /** the name of the embedding table in the weights */
    public function embeddingTable(): string
    {
        return $this->embeddingName();
    }

    /** a weight in the compute dtype (a cast of the mapped tensor when the file has another dtype: folded by the backend, or computed on the fly) */
    protected function w(string $name): Tensor|Expression
    {
        if (str_contains($name, 'layers.*.')) return ($this->row)($this->stackedWeight($this->prefix . $name, $this->dtype, (int)$this->config['num_hidden_layers']));   // (in the scan's body: this iteration's row)
        return $this->weights->converted($this->prefix . $name, $this->dtype);
    }

    /** x @ W^T for a weight W of shape [out, in] (a dense weight, or a quantised one: see QuantizedLinear) */
    /** the SwiGLU MLP under $p (gate_proj, up_proj, down_proj): down(silu(gate(x)) * up(x)) (a backend may fuse the gate and up products, the onnxruntime plugin for 4-bit weights) */
    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        if ($this->weights->has($this->real($this->prefix . $p . 'gate_up_proj.weight'))) {   // the gate and up products fused (Phi-3): the first half the gate
            $gu = $this->linear($x, $p . 'gate_up_proj');
            $f = intdiv((int)$gu->shape[$gu->ndim - 1], 2);
            $h = silu(\Skein\slice($gu, [[null, null], [null, null], [0, $f]])) * \Skein\slice($gu, [[null, null], [null, null], [$f, 2 * $f]]);
            return $this->linear($h, $p . 'down_proj');
        }
        $h = silu($this->linear($x, $p . 'gate_proj')) * $this->linear($x, $p . 'up_proj');
        return $this->linear($h, $p . 'down_proj');
    }

    protected function linear(Tensor|Expression $x, string $name): Expression
    {
        if ($this->weights->has($this->real($this->prefix . $name . '.weight')) && $this->productDtype) {   // (autocast: the operands rounded to it, the result in it)
            $y = matmul(cast($x, $this->productDtype), permute_dims(cast($this->w($name . '.weight'), $this->productDtype), [1, 0]));
            $y = $this->weights->has($this->real($this->prefix . $name . '.bias')) ? $y + cast($this->w($name . '.bias'), $this->productDtype) : $y;
        } elseif ($this->weights->has($this->real($this->prefix . $name . '.weight'))) {
            $y = matmul($this->act($x, $this->prefix . $name . '.weight'), permute_dims($this->w($name . '.weight'), [1, 0]));
            $y = $this->weights->has($this->real($this->prefix . $name . '.bias')) ? $y + $this->w($name . '.bias') : $y;   // (Qwen2's q, k, v biases)
        } else {
            $y = Quantized::linear($this->weights, $this->prefix . $name, $x, $this->dtype);
        }
        return $this->adapter ? ($this->adapter)($x, $this->prefix . $name, $y, $this->row) : $y;
    }

    /**
     * Mixed precision as torch.autocast does it (training with Float32 master weights): the products of the linear layers (the head too) take their operands
     * rounded to this dtype (BFloat16) and give their result in it (accumulated in Float32); everything else stays in the model's dtype (Float32: the
     * residual stream, the norms). null: the products in the model's dtype.
     */
    public ?DType $productDtype = null;

    /** @var ?callable(Tensor|Expression $x, string $name, Expression $y): Expression what the products of the linear layers become (a LoRA adapter: Skein\train\Lora) */
    public $adapter = null;
}

/** an Int64 tensor of one element */
function I64(int $v): Tensor
{
    return Buffer::fromString(pack('q', $v))->view(DType::Int64, [1]);
}
