<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Cast, Expression, Graph, Input, MatMul, Permute, Reshape, Silu, Slice};
use Skein\safetensors\Weights;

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
    /** (round 101) why the caches have their dtype, when load() chose it (explain() shows it: the graphs' metadata 'note') */
    public ?string $cacheNote = null;

    /**
     * The dtype the dense weights are held in (round 83): $dtype is the compute dtype, the activations between operations; a product reads its
     * weight as held, widened to $dtype (libskein's backends take the narrow weight as it is: ggml's products of a Float16 weight and a Float32
     * activation). Skein\models\load() holds the weights in the dtype asked for and computes in Float32 (llama.cpp's definition of an F16 model)
     */
    public readonly DType $weightDtype;

    /** the key/value caches by "heads" ([1, Hk, MAX, D]) or by "positions" ([1, MAX, Hk, D], llama.cpp's: GGUF models): a layout of the state, attention_kv's cacheLayout */
    public string $cacheLayout = 'heads';

    /** the shape of one layer's key or value cache in the model's layout */
    protected function cacheShape(int $hk, int $maxLen, int $d): array
    {
        return $this->cacheLayout === 'positions' ? [1, $maxLen, $hk, $d] : [1, $hk, $maxLen, $d];
    }

    /**
     * forward() with the repeated layers as one loop (Skein\scan over the layers' weights stacked [layers, ...]): the same meaning; a backend that claims
     * the scan (pjrt) compiles one layer instead of every one, forward and backward (the 1B LoRA compiles in a third of the time). Off by default: each
     * iteration's kernels are launched one by one (XLA 0.12 puts a loop with dynamic slices into a CUDA graph only with CUDA 12.9 drivers), so a step
     * runs 11-20 % slower here (plugins/pjrt/NOTES.md). It is the development mode: with XLA's autotune cache (on by default) a changed
     * model compiles in seconds. Without it, Parameters are still stacked (one AdamW update per kind of weight).
     */
    public bool $scanLayers = false;

    /** activation checkpointing in forward(): each layer keeps only its input for the backward pass and computes the rest again there (less memory,
     *  about a third more work). Llama-like models: the layers as one scan (it implies the scan); Qwen3.5: each layer on its own (Skein\Checkpoint).
     *  checkpointable() says whether the model has it */
    public bool $checkpointLayers = false;

    /** whether $checkpointLayers changes this model's training graph */
    public function checkpointable(): bool
    {
        return false;
    }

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

    /**
     * (compiler round 4, item 0) the input `valid` while padded() builds the step graph: Int64 [batch] (one sequence: [1]), the real tokens of each
     * row; the rest of the row's T is padding. Null: no padding (decoder(), forward(), the other graphs)
     */
    protected ?Input $validIn = null;

    /**
     * (compiler round 4, item 0) The step graph of decoder() with the input `valid` (Int64 [batch], or [1] without slots): the real tokens of each row;
     * the rest of a row's T is padding. A padded token changes no state the next run reads, and the outputs are the last valid token's. As the
     * attention_mask of HF's models, and vLLM's padded tokens in its Mamba layers (the state goes through unchanged where a token is padding). The
     * Generator pads a prompt's last piece to one of a few compiled sizes, so a new prompt length compiles nothing. Its own graph: decode steps keep
     * decoder()'s, which has none of the mask's operations. Null: the model has no padded form.
     */
    public function padded(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): ?Graph
    {
        return null;
    }

    /** padded()'s graph of a model whose decoder() reads validIn: decoder() built with it set */
    protected function decoderWithValid(int $maxLen, bool $embedInGraph, int $sampleK, int $slots): Graph
    {
        $this->validIn = new Input('valid', DType::Int64, [$slots ? 'batch' : 1]);
        try {
            return $this->decoder($maxLen, $embedInGraph, $sampleK, $slots);
        } finally {
            $this->validIn = null;
        }
    }

    /** per row and token, whether the token is real: Bool [B, T] (validIn) */
    protected function validMask(int|Expression $rows, int|Expression $t): Expression
    {
        return new \Skein\Less(new Reshape(new \Skein\Arange(0, $t), [1, $t]), new Reshape($this->validIn, [$rows, 1]));
    }

    /**
     * $x [B, W, ...$rest] at $n positions per row from $start (Int64 [B]): [B, $n, ...$rest], row b's x[b, start[b] + j]: a one-hot selection
     * [B, $n, W] times x (a product per row; integers, which are not below -1: the masked max)
     */
    protected function takeFrom(Expression|Tensor $x, Expression $start, int $n, int|Expression $rows, array $rest): Expression
    {
        $w = $x->shape[1];   // (a dimension of x: arange's length must be one the plan knows, not a sum computed from one)
        // (a selection, not a take at flattened positions: every row's values come from its own row, so the batcher sees the rows apart and
        // coalesces the calls; a take of a batched value at batched positions is refused there)
        $sel = new \Skein\Equal(new Reshape(new \Skein\Arange(0, $w), [1, 1, $w]), new Reshape($start, [$rows, 1, 1]) + new Reshape(new \Skein\Arange(0, $n), [1, $n, 1]));   // [rows, n, w]
        $r = (int)array_product($rest);
        $x3 = new Reshape($x, [$rows, $w, $r]);
        $got = $x3->dtype->isFloatingPoint() ? new MatMul(new Cast($sel, $x3->dtype), $x3)   // [rows, n, r]
            : new \Skein\Max(new \Skein\Where(new Reshape($sel, [$rows, $n, $w, 1]), new Reshape($x3, [$rows, 1, $w, $r]), -1), 2);   // (one selected: a max keeps the values' bound, where a sum's grows with W: ggml computes integers in Float32, exact within 2^24)
        return new Reshape($got, [$rows, $n, ...$rest]);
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
     * @param string $numerics "auto": per device, under prefer 'speed' llama.cpp's where the device has integer products of quantised
     *        activations (ggml-cuda, ggml-cpu), exact elsewhere and under the other values of prefer (resolved per device by libskein: the graph's setting
     *        'numerics', each pipeline stage its own); "exact": a product with a block-quantised weight multiplies the dequantised weight by the activation as it is; "llama.cpp":
     *        the activation of a product with a block-quantised weight (every format, and the quantised layouts) is quantised to Q8_1 first,
     *        as llama.cpp's integer products quantise it, and the product is that of the two dequantised operands (cleanup round 1: libskein writes these
     *        quantisations into the graph from its setting 'numerics', which addTo() and the Generator give it; a graph of the model computed without that
     *        setting is computed as written: exact). How a device computes it is its backend's
     *        (the ggml plugin multiplies the blocks as they are with an integer product where that is the same product, else the dequantised weight; libskein
     *        asks it, sk_backend.weight_as_is). (cleanup 8a) The formats were a list here (Q4_0, Q5_0, Q8_0, the K-quants, Q2_0, Q1_0, MXFP4): a weight in
     *        another (IQ4_XS: Qwen4-35B-A3B's experts) kept the float activation, and ggml-cuda then gathered and dequantised its chosen experts per token (33 GB at
     *        a chunk of 512 tokens, past 2^31 elements: issue #27's NaN, #29). Dense weights (F32, F16, BF16) keep the float activation, as in llama.cpp.
     */
    /**
     * The model's runtime is a project: $project (null: the default project) runs every graph of the model, under $name (in the
     * project's messages; default its model type) and $rank ('background', 'normal', 'interactive'). $slots: the sequences a Generator serves at
     * once (an int, or 'auto': as many as fit next to the weights; null: one sequence, no pools). $devices 'any': a Generator made for one device
     * may be placed over the project's devices, so that the project can arrange it. $settings: the settings of the model's graphs in the project,
     * Project::add()'s named arguments (prefer, matmulPrecision, deterministic, fusedKernels, batching, maxBatch, maxBatchTokens, stages: a
     * pipeline stage's own limits). They are given here, when the model is attached (Project::load() and Skein\models\load() pass them), and do
     * not change; a copy (withNumerics()) shares them.
     */
    public function __construct(public readonly Weights $weights, array $config, public readonly DType $dtype = DType::Float32, protected string $prefix = 'model.', ?DType $cacheDtype = null,
        string $numerics = 'exact', ?\Skein\Project $project = null, ?string $name = null, string $rank = 'normal', int|string|null $slots = null, ?string $devices = null,
        array $settings = [], ?DType $weightDtype = null)
    {
        $this->config = $config;
        $this->cacheDtype = $cacheDtype ?? $dtype;
        $this->weightDtype = $weightDtype ?? $dtype;
        if (!in_array($numerics, ['exact', 'llama.cpp', 'mixed', 'auto'], true)) throw new \ValueError("numerics must be 'exact', 'llama.cpp', 'mixed' or 'auto', not '$numerics'");
        if ($slots !== null && $slots !== 'auto' && !(is_int($slots) && $slots >= 0)) throw new \ValueError("slots is a number of sequences, or 'auto', not " . json_encode($slots));
        if (!in_array($rank, ['background', 'normal', 'interactive'], true)) throw new \ValueError("rank must be 'background', 'normal' or 'interactive', not " . json_encode($rank));
        if ($devices !== null && $devices !== 'any') throw new \ValueError("devices is 'any' (its Generators may be placed over the project's devices) or null, not " . json_encode($devices));
        $bad = array_diff(array_keys($settings), self::GRAPH_KEYS);
        if ($bad) throw new \ValueError('settings: no setting ' . implode(', ', $bad) . ' (' . implode(', ', self::GRAPH_KEYS) . ')');
        $this->numerics = $numerics;
        $this->settings = new Settings();
        $this->settings->values = ['project' => $project, 'name' => $name, 'rank' => $rank, 'slots' => $slots, 'devices' => $devices] + $settings;
    }

    /** "exact", "llama.cpp", "mixed" or "auto": the setting 'numerics' of the model's graphs (addTo()), from which libskein writes and resolves the activation quantisations per device; read as $model->numerics (__get) */
    protected string $numerics;

    /** $numerics, read-only outside the class (withNumerics() gives a copy with other numerics) */
    public function __get(string $name): string
    {
        return $name === 'numerics' ? $this->numerics : throw new \Error('Undefined property: ' . static::class . '::$' . $name);
    }

    public function __isset(string $name): bool
    {
        return $name === 'numerics';
    }

    /**
     * (round 93; cleanup 8d: every model's) The dtype of the model's recurrent states (Qwen3_5's gated delta rule layers, stateSpec()'s ssm.*; a
     * model without recurrent states ignores it): Float32, or Float16 (withStateDtype()). A Float16 state is read into Float32, advanced in Float32
     * and stored rounded to Float16 after each run (the arithmetic is Float32 either way). It is a numerics choice: stateDtypeFor() gives Float16
     * where the model's numerics resolve to other than 'exact' on the device the states live on (the Generator applies it to slot pools)
     */
    protected DType $stateDtype = DType::Float32;

    /** whether withStateDtype() chose the states' dtype: a choice the Generator keeps (else it applies stateDtypeFor() to slot pools) */
    protected bool $stateDtypeChosen = false;

    /** the dtype of the recurrent states (Float32 unless withStateDtype() made this copy) */
    public function stateDtype(): DType
    {
        return $this->stateDtype;
    }

    /** whether the recurrent states' dtype was chosen by withStateDtype() (Float32 by choice is kept; by default it may become Float16) */
    public function stateDtypeChosen(): bool
    {
        return $this->stateDtypeChosen;
    }

    /** a copy whose recurrent states are held in $dt (Float32 or Float16): the user's choice, which a Generator keeps for its slot pools too */
    public function withStateDtype(DType $dt): static
    {
        if ($dt !== DType::Float32 && $dt !== DType::Float16) throw new \ValueError("the recurrent states are Float32 or Float16, not {$dt->name}");
        $c = clone $this;
        $c->stateDtype = $dt;
        $c->stateDtypeChosen = true;
        return $c;
    }

    /** (cleanup 8d) the recurrent states' dtype on $target ("ggml:ggml-cuda:0"): Float16 where libskein resolves the model's numerics there (under
     *  its setting prefer) to other than 'exact' (Skein\numerics()), else Float32. It was the Generator's rule: Float16 for slot pools on ggml-cuda */
    public function stateDtypeFor(string $target): DType
    {
        return \Skein\numerics($this->numerics, $target, $this->setting('prefer')) === 'exact' ? DType::Float32 : DType::Float16;
    }

    /** the model's runtime and settings (the constructor's); copies of the model share them */
    private Settings $settings;

    /** the settings of the model's graphs: Project::add()'s named arguments */
    private const GRAPH_KEYS = ['prefer', 'matmulPrecision', 'deterministic', 'fusedKernels', 'batching', 'maxBatch', 'maxBatchTokens', 'stages'];

    /** the project the model's graphs run in (the constructor's, else the default) */
    public function project(): \Skein\Project
    {
        return $this->settings->values['project'] ?? \Skein\Project::default();
    }

    /** the settings of the model's graphs (the constructor's $settings: Project::add()'s named arguments) */
    public function graphSettings(): array
    {
        return array_filter(array_intersect_key($this->settings->values, array_flip(self::GRAPH_KEYS)), fn($v) => $v !== null);
    }

    /** a runtime setting as the constructor gave it (project, name, rank, slots, devices, or a graph setting; null: not set) */
    public function setting(string $key): mixed
    {
        return $this->settings->values[$key] ?? null;
    }

    /** the version of the model's tuning conclusions (a Generator applies them again when it changes) */
    public function settingsVersion(): int
    {
        return $this->settings->version;
    }

    /**
     * $g added to the model's project under its name and rank, with the model's settings, its numerics and $more (Project::add()'s named
     * arguments: a Generator's backend, options, stages ...): the graph the project runs for it
     */
    public function addTo(Graph $g, array $more = []): Graph
    {
        $this->project()->add($g, ...['name' => $this->settings->values['name'] ?? (string)($this->config['model_type'] ?? static::class), 'rank' => $this->settings->values['rank'] ?? 'normal']
            + $more + $this->graphSettings() + ['numerics' => $this->numerics]);
        return $g;
    }

    /**
     * a graph of this model with what describes it as metadata (Project::stats(), placement()): the model type, the dtype, the numerics (its
     * setting 'numerics' is given when it is added to the project: addTo(); libskein resolves "auto" per device)
     */
    protected function describe(Graph $g): Graph
    {
        $name = $this->settings->values['name'] ?? (string)($this->config['model_type'] ?? static::class);
        return $g->withMetadata(['model_type' => (string)($this->config['model_type'] ?? static::class), 'model' => $name, 'dtype' => $this->dtype->name, 'weights' => $this->weightDtype->name, 'numerics' => $this->numerics] + ($this->cacheNote !== null ? ['note' => $this->cacheNote] : []));
    }

    /**
     * Measures what is fastest for this model on each device and keeps it in a cache file shared by every model and process ($cacheFile, e.g. the
     * default: tuneFile(), the project's own tune.json or Tune::defaultFile()): per device its quantised products at batch sizes 1 to 32 with each kernel (the numerics 'llama.cpp' and 'exact'),
     * then per model and device the faster kernel and B* (the batch size from which more rows a pass give less than 15% more tokens a second). Entries
     * already in the file are spot-checked (one product measured again; a device more than 15% (plus 10 us) off three times is measured anew) and the rest reused; devices and
     * models in the file that are not these are kept. The conclusions apply to this model's Generators from their next batch: the numerics of a device
     * (when the model's are 'auto' and not configured) and its default max_batch (B*); what config() sets explicitly wins. A Generator of a model never
     * tuned reads the default cache, if there is one, without measuring. $devices: targets ("ggml:ggml-cuda:0"); default the GPUs of the loaded
     * backends (else the first CPU device). On ggml-cuda the products are also measured as MMQ up to 8 rows (where ggml takes MMVQ): the batch from
     * which MMQ wins per weight type becomes the Generators' backend option mmq_from; and the rows for which the plugin's own Q4_K product wins
     * become q4k_mma_rows (numerics 'mixed', the kernel 'mixed' of the conclusions: each product with the fastest kernel). Returns the conclusions:
     * target => ['kernel', 'max_batch', 'b_star', 'mmq_from' => [type => B], 'q4k_mma_rows' => 'from:to' | 'none', 'step_us' => [B => us],
     * 'choices' => [type|KxN => [B => kernel]]].
     */
    public function autoTune(?string $cacheFile = null, ?array $devices = null, array $batches = Tune::BATCHES): array
    {
        $cacheFile ??= $this->tuneFile() ?? throw new \InvalidArgumentException('autoTune(): no cache file (SKEIN_TUNE is "none" and the model is in no project with a cache directory)');
        $devices ??= (function () {
            $gpu = array_values(array_filter(\Skein\devices(), fn($d) => !$d['host_accessible'] && $d['backend'] === 'ggml'));
            $all = $gpu ?: array_values(array_filter(\Skein\devices(), fn($d) => $d['backend'] === 'ggml' || $d['backend'] === 'reference'));
            return array_map(fn($d) => $d['backend'] . ':' . $d['name'], array_slice($all, 0, $gpu ? count($gpu) : 1));
        })();
        $products = Tune::products($this);
        $kernels = ['llama.cpp', 'exact'];
        $model = $this->tuneKey();
        $found = [];
        Tune::update($cacheFile, function (array $data) use ($devices, $products, $kernels, $batches, $model, &$found) {
            foreach ($devices as $target) {
                [$id, $info] = Tune::device($target);
                $data['devices'][$id] = $info;
                $mine = fn() => array_filter($data['measurements'], fn($k) => str_starts_with($k, "$id|"), ARRAY_FILTER_USE_KEY);
                if ($have = $mine()) {   // spot-check: one entry measured again (the product of B=1 with the most weights of its shape)
                    $top = $products;
                    uasort($top, fn($a, $b) => $b[0] <=> $a[0]);
                    foreach ($top as $key => [, $name]) {
                        [$type, $k, $n] = explode('|', $key);
                        $mk = Tune::key($id, $type, (int)$k, (int)$n, 1, Tune::kernelOf($type, 'llama.cpp'));
                        if (!isset($have[$mk])) continue;
                        $off = fn() => abs(Tune::measure($this, $name, $target, 1, Tune::kernelOf($type, 'llama.cpp')) - $have[$mk]) > 0.15 * $have[$mk] + 10;   // (+10 us: the noise of a small product on a busy machine)
                        if ($off() && $off() && $off()) {   // stale (three times: not a hiccup of the machine): the device is measured anew
                            $data['measurements'] = array_diff_key($data['measurements'], $have);
                            foreach ($data['models'] as &$md) unset($md[$id]);
                            unset($md);
                        }
                        break;
                    }
                }
                foreach ($products as $key => [, $name]) {
                    [$type, $k, $n] = explode('|', $key);
                    $mine = array_unique(array_map(fn($kn) => Tune::kernelOf($type, $kn), $kernels));
                    if (str_contains($target, 'cuda') && Tune::kernelOf($type, 'llama.cpp') !== 'exact') $mine[] = 'mmq';   // (ggml-cuda: its MMQ against its MMVQ up to 8 rows)
                    $bs = in_array('mmq', $mine, true) ? array_unique([...$batches, 2, 3, 4, 5, 6, 7, 8]) : $batches;   // (the crossover: every B up to 8)
                    $marlin = $type === 'q4_k' && in_array('mmq', $mine, true);   // (ggml-cuda: a q4_k weight's 'exact' is the plugin's product, a candidate at every B)
                    foreach ($bs as $b) foreach ($mine as $kn) {
                        if ($kn === 'mmq' && ($b < 2 || $b > 8) || $kn === 'exact' && !$marlin && !in_array($b, $batches, true)) continue;
                        $mk = Tune::key($id, $type, (int)$k, (int)$n, $b, $kn);
                        if (!isset($data['measurements'][$mk])) $data['measurements'][$mk] = round(Tune::measure($this, $name, $target, $b, $kn), 2);
                    }
                }
                $c = Tune::conclude($products, $data['measurements'], $id, $batches, $kernels);
                if ($c) { $data['models'][$model][$id] = $c; $found[$target] = $c; }
            }
            return $data;
        });
        $this->settings->tuned = $found + ($this->settings->tuned ?? []);
        $this->settings->version++;
        return $found;
    }

    /** the tuning cache of this model: its project's own (Project::cacheDir()/tune.json) when the project has one, else Tune::defaultFile() */
    public function tuneFile(): ?string
    {
        $p = $this->settings->values['project'] ?? null;
        if ($p instanceof \Skein\Project && ($d = $p->cacheDir()) !== null) return "$d/tune.json";
        return Tune::defaultFile();
    }

    /** the conclusions of a tuning for this model per target: autoTune()'s, else (once) the default cache's for the devices there are */
    public function tuned(): array
    {
        if ($this->settings->tuned === null) {
            $this->settings->tuned = [];
            $f = $this->tuneFile();
            $data = $f && is_file($f) ? Tune::read($f) : null;
            if ($data && ($data['format'] ?? 0) <= Tune::FORMAT && isset($data['models'][$this->tuneKey()])) {
                foreach (\Skein\devices() as $d) {
                    $t = $d['backend'] . ':' . $d['name'];
                    try { [$id] = Tune::device($t); } catch (\Throwable) { continue; }
                    if (isset($data['models'][$this->tuneKey()][$id])) $this->settings->tuned[$t] = $data['models'][$this->tuneKey()][$id];
                }
            }
        }
        return $this->settings->tuned;
    }

    /** the model in the tuning cache: its class, file (name and size) and numerics (also the key of a Generator's measured placement) */
    public function tuneKey(): string
    {
        $p = $this->weights->path;
        return static::class . '|' . basename($p) . '|' . (is_file($p) ? filesize($p) : 0) . '|' . $this->dtype->name . ($this->weightDtype === $this->dtype ? '' : '|' . $this->weightDtype->name);
    }

    /** this model with its numerics set (a copy: the weights are shared) */
    public function withNumerics(string $numerics): static
    {
        if (!in_array($numerics, ['exact', 'llama.cpp', 'mixed', 'auto'], true)) throw new \ValueError("numerics must be 'exact', 'llama.cpp', 'mixed' or 'auto', not '$numerics'");
        $c = clone $this;
        $c->numerics = $numerics;
        return $c;
    }

    /**
     * the activation x of a product with the weight $name: under the weight's folded transform where it has one (Weights::rotation()). Whether
     * the product reads it quantised (llama.cpp's Q8_1 activation of a block-quantised weight) is libskein's, from the graph's setting
     * 'numerics' (cleanup round 1: one owner; the model's numerics are that setting: addTo(), the Generator's projects)
     */
    protected function act(Tensor|Expression $x, string $name): Tensor|Expression
    {
        $r = $this->weights->rotation($this->real($name));
        return $r ? $this->rotated($x, $r) : $x;
    }

    /**
     * x under a weight's folded transform (Weights::rotation(): prism.hadamard): the signs D, then per block of B features the normalised
     * Hadamard matrix H_B (symmetric, H_B H_B = I), as a product with it; $inverse: H_B first, then D (a row looked up in a rotated table).
     * A 'perm' reorders the features first (Weights::rotation()).
     * One rotation of an activation that several products read (q, k, v; gate and up).
     */
    protected function rotated(Tensor|Expression $x, array $r, bool $inverse = false): Tensor|Expression
    {
        $this->rotatedCache ??= new \WeakMap();
        if (!is_object($x)) return $x;
        $key = ($inverse ? 'i' : 'f') . $r['block'] . ($r['signs'] ? '|' . md5(implode(',', $r['signs'])) : '') . (isset($r['perm']) ? '|' . implode(',', $r['perm']) : '');
        if (isset($this->rotatedCache[$x][$key])) return $this->rotatedCache[$x][$key];
        $x0 = $x;
        $b = $r['block'];
        $k = (int)$x->shape[$x->ndim - 1];
        $d = $r['signs'] ? Tensor::fromArray($r['signs'], $this->dtype) : null;
        $shape = [];
        for ($i = 0; $i < $x->ndim - 1; $i++) $shape[] = $x->shape[$i];
        $h = fn($v) => new Reshape(new MatMul(new Reshape($v, [...$shape, intdiv($k, $b), $b]), self::hadamardMatrix($b, $this->dtype)), [...$shape, $k]);
        if (isset($r['perm'])) {   // [.., a, b, c] -> [.., b, a, c]
            $n = count($shape);
            $x = new Reshape(new Permute(new Reshape($x, [...$shape, ...$r['perm']]), [...range(0, $n - 1), $n + 1, $n, $n + 2]), [...$shape, $k]);
        }
        $y = $inverse ? ($d ? $h($x) * $d : $h($x)) : $h($d ? $x * $d : $x);
        $c = $this->rotatedCache[$x0] ?? [];
        $c[$key] = $y;
        $this->rotatedCache[$x0] = $c;
        return $y;
    }

    private ?\WeakMap $rotatedCache = null;

    /** the normalised Sylvester-Walsh-Hadamard matrix of order $n (a power of two): H[i][j] = (-1)^popcount(i & j) / sqrt(n), symmetric and its own inverse */
    public static function hadamardMatrix(int $n, DType $dtype = DType::Float32): Tensor
    {
        static $made = [];
        return $made["$n|{$dtype->name}"] ??= (function () use ($n, $dtype) {
            $s = 1 / sqrt($n);
            $rows = [];
            for ($i = 0; $i < $n; $i++) {
                $row = [];
                for ($j = 0; $j < $n; $j++) $row[] = substr_count(decbin($i & $j), '1') & 1 ? -$s : $s;
                $rows[] = $row;
            }
            return Tensor::fromArray($rows, $dtype);
        })();
    }

    /** the embedding rows of the tokens $ids ([..] => [.., hidden]) in the compute dtype: a lookup in the table, then the table's inverse transform where it has one (prism.hadamard) */
    protected function embedding(Tensor|Expression $ids): Tensor|Expression
    {
        $name = $this->embeddingName();
        $x = $this->widen(new \Skein\Take($this->weights->converted($name, $this->weightDtype), $ids, 0));
        return ($r = $this->weights->rotation($name, true)) ? $this->rotated($x, $r, true) : $x;
    }

    /** new keys or values in the dtype of the caches (as they are when it is the compute dtype) */
    protected function toCache(Expression $x): Expression
    {
        return $this->cacheDtype === $this->dtype ? $x : new Cast($x, $this->cacheDtype);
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

    /** (round 95) the recipe that builds this model's batch decoder and states, or null: the class's own graphs (withRecipe()) */
    protected ?\Skein\Llm\CausalRecipe $recipe = null;

    /**
     * (round 95) This model with its batch decoder (decoder() with slots) and its states built by a SkeinLang recipe (models/llm/*.skein through its
     * generated facade, Skein\Llm\<Class>; null: the one of this class's name) instead of this class's PHP graph: the same inputs and outputs, so a
     * Generator runs it unchanged (one graph of run-time sizes: rows and tokens bound at each run). A copy; the weights are shared.
     */
    public function withRecipe(?\Skein\Llm\CausalRecipe $recipe = null): static
    {
        if ($recipe === null) {
            $facade = 'Skein\\Llm\\' . (new \ReflectionClass($this))->getShortName();
            if (!class_exists($facade)) throw new \LogicException(static::class . '::withRecipe(): no recipe facade ' . $facade);
            $recipe = new $facade($this->weights, $this->config, $this->weightDtype, $this->cacheDtype);
        }
        $c = clone $this;
        $c->recipe = $recipe;
        return $c;
    }

    /** the recipe (withRecipe()), or null */
    public function recipe(): ?\Skein\Llm\CausalRecipe
    {
        return $this->recipe;
    }

    /** decoder() of a model with a recipe: its batch form built by the recipe (stateDtype: the recurrent states' dtype) */
    protected function recipeDecoder(int $maxLen, bool $embedInGraph, int $sampleK, int $slots, DType $stateDtype): Graph
    {
        if ($slots <= 0 || !$embedInGraph) throw new \LogicException(static::class . '::decoder(): a recipe builds the batch form (the Generator\'s slots), with the tokens in the graph');
        $r = $this->recipe;
        $r->stateDtype = $stateDtype;
        $out = $r->step('batch', 'seq', $maxLen, $slots)->outputs;
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new \Skein\Topk($out['logits'], $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $out['logits'], 'next' => $out['next']] + $extra + array_diff_key($out, ['logits' => 1, 'next' => 1])));
    }

    /** (compiler 4, item 1+4) flatDecoder() of a model with a recipe: the recipe's flat step (CausalRecipe::flatStep()); a LogicException when it has none */
    protected function recipeFlatDecoder(int $maxLen, int $rows, int $pool, int $sampleK, DType $stateDtype): Graph
    {
        $r = $this->recipe;
        $r->stateDtype = $stateDtype;
        $out = $r->flatStep($rows, $maxLen, $pool)->outputs;
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new \Skein\Topk($out['logits'], $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $out['logits'], 'next' => $out['next']] + $extra + array_diff_key($out, ['logits' => 1, 'next' => 1])));
    }

    /** stateSpec() of a model with a recipe: the recipe's states for one sequence */
    protected function recipeStateSpec(int $maxLen, DType $stateDtype): array
    {
        $this->recipe->stateDtype = $stateDtype;
        return $this->recipe->stateSpec($maxLen, 1);
    }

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
     * The graph of $seqLen tokens from the start with the logits of every one (training, scoring): input `tokens` (Int64 [seqLen]); outputs `logits` (Float32 [seqLen, vocab]) and `next`.
     * No caches: the tokens attend to each other with attention()'s causal mask (the same attention as the step graph's attention_kv), recurrent states start at zero.
     * $batch > 0: that many sequences, `tokens` [batch, seqLen], `logits` [batch, seqLen, vocab] (Llama's; data-parallel training shards the batch).
     */
    public function forward(int $seqLen, int $batch = 0): Graph
    {
        throw new \LogicException(static::class . ' has no forward()');
    }

    /** the model directory it was loaded from (load()); trainable() reads it again */
    public ?string $source = null;

    /**
     * A copy of this model whose weights can be trained: the same checkpoint, its weights as values that training updates (parameters()) instead
     * of constants. It computes in $compute (default: this model's dtype) and keeps the weights in $master; when $compute is narrower (BFloat16,
     * Float16) the weights stay Float32 and the model reads them converted. $project: where the values are made (null: the default project's
     * device). Skein\train\Trainer makes it for you, on the devices it trains on.
     */
    public function trainable(?DType $compute = null, DType $master = DType::Float32, ?\Skein\Project $project = null): static
    {
        if ($this->weights instanceof \Skein\train\Parameters) return $this;
        if ($this->source === null || !is_dir($this->source)) {
            throw new \LogicException('Only a model loaded from a model directory (config.json and safetensors) can be trained; a GGUF file\'s quantised weights cannot');
        }
        $p = new \Skein\train\Parameters($this->source);
        $p->project = $project;
        $c = $compute ?? $this->dtype;
        if ($c !== $master && $c !== DType::Float64) $p->master = $master;
        $m = load($this->source, $c, $this->numerics, weights: $p);
        $m->forward(2);   /* (reads every weight once: parameters() lists them all) */
        return $m;
    }

    /**
     * The trainable weights of a model from trainable(): name => current value (training writes the new values into these tensors). A model
     * loaded for inference has none: it is an error.
     *
     * @return array<string, Tensor>
     */
    public function parameters(): array
    {
        if (!$this->weights instanceof \Skein\train\Parameters) throw new \LogicException('This model is loaded for inference: its trainable copy is $model->trainable() (Skein\\train\\Trainer makes one)');
        return $this->weights->values;
    }

    /**
     * The graph inputs that stand for the trainable weights (name => Input, the same names as parameters()): what an optimizer differentiates
     * the loss by (Optimizer::graph($loss, $model->parameterInputs())). Only for a model from trainable().
     *
     * @return array<string, \Skein\Input>
     */
    public function parameterInputs(): array
    {
        return array_intersect_key($this->weights->inputs, $this->parameters());
    }

    /** zeroed state tensors for a context of $maxLen tokens ($spec: other names, dtypes and shapes than stateSpec()'s). $on: per state the device it is made on (absent or null: host memory) */
    public function newState(int $maxLen, ?array $spec = null, array $on = []): array
    {
        $out = [];
        foreach ($spec ?? $this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            $n = max(1, (int)array_product($shape));
            $d = $on[$name] ?? null;
            if ($d && $n > 1) {
                // (issue #24) a state for a device is made there: one zero repeated (a broadcast view of one element), which the device's backend writes in
                // its own memory. Made as a host Buffer and moved, every slot's state was in host memory at once while a model loaded: 32 slots of the
                // 27B, 26 GB, killed under MemoryMax=20G
                try {
                    $out[$name] = (new Buffer($dt->byteSize()))->view($dt, array_fill(0, count($shape), 1))->broadcastTo($shape)->to($d);
                    continue;
                } catch (\Throwable) {
                    // (a backend that takes whole tensors only: through host memory, one state at a time)
                }
            }
            $t = (new Buffer($n * $dt->byteSize()))->view($dt, $shape);
            $out[$name] = $d ? $t->to($d) : $t;
            unset($t);
        }
        return $out;
    }

    /** the embedding of one token id as a [1, 1, hidden] tensor in the compute dtype (the row is read from the file; nothing else of the table is touched) */
    public function embed(int $token): Tensor
    {
        $row = $this->weights->row($this->embeddingName(), $token);
        $x = new Cast(new Reshape($row, [1, 1, $this->hiddenSize()]), $this->dtype);
        return (($r = $this->weights->rotation($this->embeddingName(), true)) ? $this->rotated($x, $r, true) : $x)->compute();
    }

    abstract protected function embeddingName(): string;

    /**
     * the head's weight: transformers' rule. Tied (tie_word_embeddings, or its configuration class's default: internal\config()), the embedding,
     * and an lm_head.weight in the file is not read (Qwen3-0.6B's file carries one: Skein trained it as a second table, 155.6M parameters more
     * than transformers trains); untied, lm_head.weight, and a file without it is an error (transformers would make a random head). A GGUF
     * file's configuration says tied where it has no output.weight
     */
    protected function headName(): string
    {
        $tie = $this->config['tie_word_embeddings'] ?? null;
        if ($tie === null) throw new \LogicException("The model's configuration does not say whether its head is the embedding (tie_word_embeddings), and its model_type '" . ($this->config['model_type'] ?? '') . "' has no default known to Skein");
        if ($tie) return $this->embeddingName();
        if (!$this->weights->has('lm_head.weight')) throw new \RuntimeException("The model's configuration says its head is a weight of its own (tie_word_embeddings false), and the weights have no lm_head.weight");
        return 'lm_head.weight';
    }

    /** the name of the embedding table in the weights */
    public function embeddingTable(): string
    {
        return $this->embeddingName();
    }

    /** a weight in the compute dtype (a cast of the mapped tensor when the file has another dtype: folded by the backend, or computed on the fly) */
    protected function w(string $name): Tensor|Expression
    {
        if (str_contains($name, 'layers.*.')) return $this->widen(($this->row)($this->stackedWeight($this->prefix . $name, $this->weightDtype, (int)$this->config['num_hidden_layers'])));   // (in the scan's body: this iteration's row)
        return $this->held($this->prefix . $name);
    }

    /** the weight $fullName as held ($weightDtype), widened to the compute dtype */
    protected function held(string $fullName): Tensor|Expression
    {
        // (round 100) a block-quantised weight (a GGUF block format, or a quantised layout libskein converts: AutoAWQ, GPTQ) read in the compute dtype
        // at once: rounded to a narrow $weightDtype and widened again it was no longer the block weight a backend's products read (ggml: "a
        // block-quantised weight that is not in host memory" for every AWQ checkpoint)
        if ($this->weights->quantFormat($fullName) !== null || $this->weights->layout($fullName) !== null) return $this->weights->converted($fullName, $this->dtype);
        return $this->widen($this->weights->converted($fullName, $this->weightDtype));
    }

    /**
     * $e in $dt: itself where it has that dtype. A cast to the dtype a value has is no operation, but in a placement over several devices a graph with such casts got a stage of
     * its own for each of them, on a device that claims nothing, and a stage that computes only an alias of its input is an error (Qwen4Exp, round archs2)
     */
    protected function cast(Expression|Tensor $e, DType $dt): Expression|Tensor
    {
        return $e->dtype === $dt ? $e : new Cast($e, $dt);
    }

    /** x (read from a held weight: a row of the embedding table) in the compute dtype */
    protected function widen(Tensor|Expression $x): Tensor|Expression
    {
        return $this->weightDtype === $this->dtype ? $x : new Cast($x, $this->dtype);
    }

    /** x @ W^T for a weight W of shape [out, in] (a dense weight, or a quantised one: see QuantizedLinear) */
    /** the SwiGLU MLP under $p (gate_proj, up_proj, down_proj): down(silu(gate(x)) * up(x)) (a backend may fuse the gate and up products: ggml-cuda with its GLU) */
    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        if ($this->weights->has($this->real($this->prefix . $p . 'gate_up_proj.weight'))) {   // the gate and up products fused (Phi-3): the first half the gate
            $gu = $this->linear($x, $p . 'gate_up_proj');
            $f = intdiv((int)$gu->shape[$gu->ndim - 1], 2);
            $h = new Silu(new Slice($gu, [[null, null], [null, null], [0, $f]])) * new Slice($gu, [[null, null], [null, null], [$f, 2 * $f]]);
            return $this->linear($h, $p . 'down_proj');
        }
        $h = new Silu($this->linear($x, $p . 'gate_proj')) * $this->linear($x, $p . 'up_proj');
        return $this->linear($h, $p . 'down_proj');
    }

    protected function linear(Tensor|Expression $x, string $name): Expression
    {
        if (Quantized::isQuantized($this->weights, $this->prefix . $name)) {   // compressed-tensors 4-bit: matmul_nbits (a fused kernel where a backend has one); the other layouts are weights libskein converts
            // under 'mixed' (and 'auto', which resolves to it under prefer 'speed' on ggml-cuda and ggml-cpu) with llama.cpp's Q8_1 activation:
            // ggml's integer product of the weight's blocks (exact numerics there make the weight dense: a 4-bit 27B does not fit on a 24 GB card)
            $y = Quantized::linear($this->weights, $this->prefix . $name, $x, $this->weightDtype);   // (the scales as held: a product of a Float32 activation)
        } elseif ($this->weights->has($this->real($this->prefix . $name . '.weight')) && $this->productDtype) {   // (autocast: the operands rounded to it, the result in it)
            $y = new MatMul(new Cast($x, $this->productDtype), new Permute(new Cast($this->w($name . '.weight'), $this->productDtype), [1, 0]));
            $y = $this->weights->has($this->real($this->prefix . $name . '.bias')) ? $y + new Cast($this->w($name . '.bias'), $this->productDtype) : $y;
        } elseif ($this->weights->has($this->real($this->prefix . $name . '.weight'))) {
            $y = new MatMul($this->act($x, $this->prefix . $name . '.weight'), new Permute($this->w($name . '.weight'), [1, 0]));
            $y = $this->weights->has($this->real($this->prefix . $name . '.bias')) ? $y + $this->w($name . '.bias') : $y;   // (Qwen2's q, k, v biases)
        } else {
            $y = Quantized::linear($this->weights, $this->prefix . $name, $x, $this->weightDtype);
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
