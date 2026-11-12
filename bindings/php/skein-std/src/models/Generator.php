<?php
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\Graph;

/**
 * Runs a model over one graph, CausalLM::decoder(): the prompt goes through it a chunk at a time, then one token at a time. It owns the state tensors (key/value caches,
 * recurrent states) and the fixed input tensors, and writes every run's new state over the old one with computeInto() (no allocation per token). With the CUDA graph option
 * a run is replayed from a captured graph: the state, the inputs and the outputs then live in GPU memory at fixed addresses, and only the next token id (or the logits, when
 * sampling) comes back.
 *
 * Options: backend ('onnxruntime' by default when it is there; 'ggml' with device 'ggml-vulkan:0' / 'ggml-cuda:0', the first ggml device by default), providers (['cuda', 'cpu']), cuda_graph (bool), embedInGraph (false: the embedding rows are looked up on the host and given to the
 * graph, which keeps the embedding table out of GPU memory), session_dir (default: sessions/ in the cache directory, '' to turn it off: weights that are mapped files are handed to onnxruntime as files, not as memory it copies), sampleK (K > 0: the graph also picks the K highest logits on the device, and greedy and sampled decoding both use them: only K numbers
 * and K token ids come back per token; sampling is then limited to the K most likely tokens), prefillChunk (the tokens of the prompt per run, default 512, at most maxLen: halved
 * when a chunk does not fit in the device's memory; 1 feeds the prompt token by token, which is never the default), threads, and any other option of withBackend().
 * Chunks and steps run the same graph, so its weights are on the device once. A backend that compiles per shape (pjrt, iree) or replays CUDA graphs sees few sizes:
 * the chunk, then the rest of the prompt in powers of two, then 1.
 */
final class Generator
{
    public private(set) int $position = 0;
    private Graph $graph;
    private ?array $state = null;
    /** with CUDA graphs the new state goes to a second set of tensors and the roles swap every step: a run that writes over its own input cannot be replayed (the output aliases an input) */
    private ?array $spare = null;
    private Tensor $tokenT;
    private Tensor $positionT;
    private ?Tensor $embedsT = null;
    private Tensor $nextT;
    private ?Tensor $logitsT = null;
    private int $sampleK = 0;
    private ?Tensor $topV = null;
    private ?Tensor $topI = null;
    private ?object $device = null;
    /** runs after which a placement's plan is checked for the devices of the states */
    private int $settle = 0;
    private bool $embedInGraph;
    private bool $graphMode;
    private ?Graph $embedGraph = null;
    /** the prompt goes through decoder() this many tokens at a time (the remainder in one run, or, $bucketed, in runs of powers of two) */
    public private(set) int $chunk = 512;
    /** the backend compiles per shape (pjrt, iree) or replays CUDA graphs: T only from a few sizes (the chunk, powers of two, 1) */
    private bool $bucketed = false;
    /** per T > 1: the tokens (or embeds) tensor of that size at a fixed address */
    private array $tokensBy = [];
    private array $embedsBy = [];

    public readonly CausalLM $model;

    private function underContext(Graph $g): Graph
    {
        return $this->context ? $g->withContext($this->context) : $g;
    }

    /**
     * @param ?\Skein\Context $context the context of its graphs (Graph::withContext(): priority, matmul precision, ...); a GGUF model's numerics
     *        "auto" resolve with its priority for this generator's device (CausalLM::resolvedNumerics())
     */
    public function __construct(CausalLM $model, public readonly int $maxLen = 2048, array $options = [], public readonly ?\Skein\Context $context = null)
    {
        $backend = $options['backend'] ?? (isset(\Skein\backends()['onnxruntime']) ? 'onnxruntime' : 'reference');
        if ($model->numerics === 'auto') {
            $dev = $backend === 'ggml' ? ($options['device'] ?? (\Skein\backends()['ggml'][0] ?? null)) : $backend;
            $model = $model->withNumerics($model->resolvedNumerics($dev, $context?->toArray()['priority'] ?? null));
        }
        $this->model = $model;
        $this->embedInGraph = $options['embedInGraph'] ?? true;
        $this->graphMode = (bool)($options['cuda_graph'] ?? false);
        $providers = $options['providers'] ?? ['cpu'];
        if ($providers[0] !== 'cpu' && str_starts_with($providers[0], 'cuda')) {
            $this->device = new \Skein\onnx\CudaDevice((int)(explode(':', $providers[0])[1] ?? 0));
        }
        if ($backend === 'ggml') {   // the states, the token and the position live on its device
            $this->device = self::deviceOf('ggml', $options['device'] ?? (\Skein\backends()['ggml'][0] ?? throw new \RuntimeException('The ggml plugin has no device')));
        }
        $opts = array_diff_key($options, ['backend' => 1, 'embedInGraph' => 1, 'prefillChunk' => 1, 'sampleK' => 1, 'mtp' => 1]);
        $this->sampleK = (int)($options['sampleK'] ?? 0);
        if ($backend === 'onnxruntime' && !isset($opts['session_dir'])) {
            // weights that are mapped files are given to onnxruntime as files (it maps them and copies to the device straight from the mapping) instead of as memory it copies first
            $dir = \Skein\safetensors\Weights::cacheDir() . '/sessions';
            if (is_dir($dir) || @mkdir($dir, 0777, true)) {
                $opts['session_dir'] = $dir;
            }
        }
        if (($opts['session_dir'] ?? null) === '') {
            unset($opts['session_dir']);
        }
        if (($k = (int)($options['mtp'] ?? 0)) > 0) {
            $this->initSpeculative($k, $backend, $opts);
            return;
        }
        $stateDev = [];   // per state: the device it lives on (null: host memory)
        if (isset($opts['devices'])) {
            // placement: every state lives on the device of the stage that reads it and is updated in place there (no state crosses between host and device per step);
            // CUDA graphs only for a plan of one stage on a GPU (stages of a split take activations that move every step)
            $step = $model->decoder($maxLen, $this->embedInGraph, $this->sampleK);
            // cuda_graph: the onnxruntime stages replay CUDA graphs (the placement keeps their inputs and outputs at fixed device addresses)
            $placed = array_diff_key($opts, ['cuda_graph' => 1]) + ($this->graphMode ? ['stage_options' => ['onnxruntime' => ['cuda_graph' => true]]] : []);
            $this->graph = $this->underContext($step->withBackend($options['backend'] ?? 'auto', $placed));
            $this->state = $model->newState($maxLen);   // the plan for the tensors the runs will take
            $planInputs = ['position' => self::scalar(0)] + $this->state + ($this->embedInGraph ? ['tokens' => self::scalar(0)] : []);
            $plan = $this->graph->placement($planInputs);
            $at = fn(array $i) => self::deviceOf($i['backend'], $i['device']);
            foreach (array_keys($model->newState(1)) as $k) {
                $stateDev[$k] = isset($plan['inputs'][$k]) ? $at($plan['inputs'][$k]) : null;
            }
            $one = count($plan['stages']) === 1 ? $at($plan['stages'][0]) : null;
            $this->device = $one;   // the small inputs and outputs: on the device of a one-stage plan, else in host memory
            if ($this->graphMode && $one !== null) {
                $this->graph = $this->underContext($step->withBackend($options['backend'] ?? 'auto', $opts));
            }   // several stages: the onnxruntime stages replay graphs (stage_options above); the states alternate between two sets below all the same
        } else {
            $this->graph = $this->underContext($model->decoder($maxLen, $this->embedInGraph, $this->sampleK)->withBackend($backend, $backend === 'reference' ? [] : $opts));
        }
        $this->state ??= $model->newState($maxLen);
        foreach ($this->state as $k => $t) {
            $d = array_key_exists($k, $stateDev) ? $stateDev[$k] : $this->device;
            if ($d) {
                $this->state[$k] = $t->to($d);
            }
            $stateDev[$k] = $d;
        }
        $dev = fn(Tensor $t) => $this->device ? $t->to($this->device) : $t;
        $this->tokenT = $dev(self::scalar(0));
        $this->positionT = $dev(self::scalar(0));
        $this->nextT = $dev(self::scalar(0));
        if ($this->sampleK > 0) {
            $this->topV = $dev((new Buffer(4 * $this->sampleK))->view(DType::Float32, [1, $this->sampleK]));
            $this->topI = $dev((new Buffer(8 * $this->sampleK))->view(DType::Int64, [1, $this->sampleK]));
        }
        if (!$this->embedInGraph) {
            $h = $model->hiddenSize();
            $this->embedsT = $dev((new Buffer($h * $model->dtype->byteSize()))->view($model->dtype, [1, 1, $h]));
        }
        $this->chunk = max(1, min($maxLen, (int)($options['prefillChunk'] ?? 512)));
        $this->bucketed = in_array($backend, ['pjrt', 'iree'], true) || $this->graphMode;
        $this->settle = isset($opts['devices']) ? 3 : 0;
        if ($this->graphMode) {
            $this->spare = $model->newState($maxLen);
            foreach ($this->spare as $k => $t) {
                if ($stateDev[$k]) {
                    $this->spare[$k] = $t->to($stateDev[$k]);
                }
            }
            foreach ($model->inPlaceStates() as $k) {
                $this->spare[$k] = $this->state[$k];   // written over itself: no second copy of a cache that is gigabytes at a long context
            }
        }
    }

    /** the Buffers\Device of a placement target's device (null: host memory) */
    private static function deviceOf(string $backend, string $device): ?object
    {
        if ($backend === 'onnxruntime' && str_starts_with($device, 'cuda')) {
            return new \Skein\onnx\CudaDevice((int)(explode(':', $device)[1] ?? 0));
        }
        if ($backend === 'iree' && $device !== 'cpu') {
            return new \Skein\iree\Device($device);
        }
        if ($backend === 'ggml') {
            return new \Skein\ggml\Device($device);
        }
        return null;
    }

    /** speculative decoding with the model's multi-token-prediction head: the round graph of Qwen3_5::speculative() and its tensors (greedy only) */
    private int $mtpK = 0;
    private ?Tensor $fixedT = null;
    private ?Tensor $pmT = null;
    private ?int $fixedNow = null;
    private ?Tensor $nextTokensT = null;
    private ?Tensor $nextPositionT = null;
    /** rounds after the prompt, and the drafts they accepted (acceptance = accepted / (rounds * k)) */
    public private(set) int $rounds = 0;
    public private(set) int $accepted = 0;

    private function initSpeculative(int $k, string $backend, array $opts): void
    {
        if (!$this->model instanceof Qwen3_5 || !$this->model->hasMtp()) {
            throw new \InvalidArgumentException('The option mtp needs a model with a multi-token-prediction head (Qwen3.5 checkpoints with mtp.*)');
        }
        $this->mtpK = $k;
        $this->embedInGraph = true;
        $this->graph = $this->underContext($this->model->speculative($this->maxLen, $k)->withBackend($backend, $backend === 'reference' ? [] : $opts));
        $spec = $this->model->speculativeStateSpec($this->maxLen);
        $dev = fn(Tensor $t) => $this->device ? $t->to($this->device) : $t;
        $this->state = array_map($dev, $this->model->newState($this->maxLen, $spec));
        if ($this->graphMode) {   // the states that are not written in place alternate between two sets (a replayed graph keeps its addresses)
            $this->spare = [];
            foreach ($this->model->newState($this->maxLen, $spec) as $name => $t) {
                // the MTP layer's caches are written several times in a round (a chain of draft steps): not over the memory they are read from
                $inPlace = (str_starts_with($name, 'k.') || str_starts_with($name, 'v.')) && !str_ends_with($name, '.mtp');
                $this->spare[$name] = $inPlace ? $this->state[$name] : $dev($t);
            }
        }
        $this->tokenT = $dev(self::scalar(0, $k + 1));
        $this->positionT = $dev(self::scalar(0));
        $this->fixedT = $dev(self::scalar(0));
        $this->pmT = $dev(self::scalar(0, $k + 2));
        $this->nextTokensT = $dev(self::scalar(0, $k + 1));
        $this->nextPositionT = $dev(self::scalar(0));
        $this->nextT = $this->nextPositionT;
    }

    /** one round: $tokens (k + 1 ids) or the next.tokens of the last round, $fixed as in Qwen3_5::speculative(). @return array{list<int>, int} p and m */
    private function round(?array $tokens, int $fixed): array
    {
        $k = $this->mtpK;
        if ($this->position + $k + 1 > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full");
        }
        if ($tokens !== null) {
            $this->put($this->tokenT, Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$k + 1]));
            $this->put($this->positionT, self::scalar($this->position));
        } else {   // the tokens and the position of this round are what the last one computed: device to device, no upload
            copy_into($this->tokenT, $this->nextTokensT);
            copy_into($this->positionT, $this->nextPositionT);
        }
        if ($this->fixedNow !== $fixed) {
            $this->put($this->fixedT, self::scalar($fixed));
            $this->fixedNow = $fixed;
        }
        $into = ['pm' => $this->pmT, 'next.tokens' => $this->nextTokensT, 'next.position' => $this->nextPositionT];
        foreach (($this->spare ?? $this->state) as $name => $t) {
            $into["out.$name"] = $t;
        }
        $this->graph->computeInto($into, ['tokens' => $this->tokenT, 'position' => $this->positionT, 'fixed' => $this->fixedT] + $this->state);
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $host = fn(Tensor $t) => $this->device ? $t->to(\Buffers\CpuDevice::get()) : $t;
        $pm = array_map('intval', $host($this->pmT)->jsonSerialize());   // one read: p_0..p_k and m
        $m = array_pop($pm);
        $p = $pm;
        $this->position += $m + 1;
        return [$p, $m];
    }

    /** greedy generation by speculative rounds: the prompt k + 1 tokens at a time, then p_0..p_m of every round */
    private function generateSpeculative(array $prompt, int $maxNew, array $stop): \Generator
    {
        $k = $this->mtpK;
        $p = [];
        $m = 0;
        for ($i = 0; $i < count($prompt); $i += $k + 1) {
            $chunk = array_slice($prompt, $i, $k + 1);
            [$p, $m] = $this->round(array_pad($chunk, $k + 1, 0), count($chunk) - 1);
        }
        $new = [$p[$m]];
        $n = 0;
        while (true) {
            foreach ($new as $tok) {
                yield $tok;
                if (in_array($tok, $stop, true) || ++$n === $maxNew) {
                    return;
                }
            }
            [$p, $m] = $this->round(null, -1);
            $this->rounds++;
            $this->accepted += $m;
            $new = array_slice($p, 0, $m + 1);
        }
    }

    private static function scalar(int $v, int $n = 1): Tensor
    {
        return Buffer::fromString(pack('q', $v) . str_repeat("\0", 8 * ($n - 1)))->view(DType::Int64, [$n]);
    }

    /** $dst (host or device memory, fixed address) gets the elements of $src */
    private function put(Tensor $dst, Tensor $src): void
    {
        copy_into($dst, $src);
    }

    /** the zeroed state again: a new sequence */
    public function reset(): void
    {
        $this->position = 0;
        foreach ($this->model->newState($this->maxLen) as $k => $fresh) {
            copy_into($this->state[$k], $fresh);
        }
    }

    /** the embedding row of a token on the host: the row is read from the file (nothing else of the table is touched) and converted to the compute dtype */
    private function embedRow(int $token): Tensor
    {
        $row = $this->model->weights->row($this->model->embeddingTable(), $token);
        $h = $this->model->hiddenSize();
        $dt = $this->model->dtype;
        if ($row->dtype === $dt) {
            return \Skein\reshape($row, [1, 1, $h])->compute();
        }
        $this->embedGraph ??= (function () use ($row, $h, $dt) {
            $x = new \Skein\Input('row', $row->dtype, [$h]);
            return new Graph(['e' => \Skein\cast(\Skein\reshape($x, [1, 1, $h]), $dt)]);   // computed by the reference backend: a row is 10 KB
        })();
        return $this->embedGraph->withBackend('reference')->compute(['row' => $row])[0];
    }

    /**
     * Feeds one token at the next position. Returns the greedy next token, or null when $logits is true (the logits are then in logits()).
     */
    public function step(int $token, bool $logits = false): ?int
    {
        return $this->run([$token], $logits);
    }

    /** a device (or host) tensor of $n elements at a fixed address for runs of $n tokens */
    private function tokensOf(int $n): Tensor
    {
        if ($n === 1) return $this->tokenT;
        return $this->tokensBy[$n] ??= ($this->device ? self::scalar(0, $n)->to($this->device) : self::scalar(0, $n));
    }

    private function embedsOf(int $n): Tensor
    {
        if ($n === 1) return $this->embedsT;
        $h = $this->model->hiddenSize();
        $t = (new Buffer($n * $h * $this->model->dtype->byteSize()))->view($this->model->dtype, [1, $n, $h]);
        return $this->embedsBy[$n] ??= ($this->device ? $t->to($this->device) : $t);
    }

    /** $tokens through decoder() at the next position: the states advance by count($tokens); the outputs of the last token (see step()) */
    private function run(array $tokens, bool $logits = false): ?int
    {
        $n = count($tokens);
        if ($this->position + $n > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full");
        }
        $this->put($this->positionT, self::scalar($this->position));
        $inputs = ['position' => $this->positionT] + $this->state;
        if ($this->embedInGraph) {
            $this->put($this->tokensOf($n), Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$n]));
            $inputs['tokens'] = $this->tokensOf($n);
        } else {
            $rows = $n === 1 ? $this->embedRow($tokens[0])
                : $this->model->weights->rows($this->model->embeddingTable(), $tokens, [1, $n, $this->model->hiddenSize()]);   // (read and dequantised in one go)
            if ($n > 1 && $rows->dtype !== $this->model->dtype) $rows = (new Graph(['e' => \Skein\cast($rows, $this->model->dtype)]))->withBackend('reference')->compute([])[0];
            $this->put($this->embedsOf($n), $rows);
            $inputs['embeds'] = $this->embedsOf($n);
        }
        $into = [];
        foreach (($this->spare ?? $this->state) as $k => $t) {
            $into["out.$k"] = $t;
        }
        if ($this->sampleK > 0) {
            if ($logits) {
                throw new \LogicException('The full logits are not computed with the sampleK option: use candidates()');
            }
            $into['top.values'] = $this->topV;
            $into['top.indices'] = $this->topI;
        } elseif ($logits) {
            $this->logitsT ??= (function () {
                $t = (new Buffer(4 * $this->model->vocabSize()))->view(DType::Float32, [1, $this->model->vocabSize()]);
                return $this->device && $this->graphMode ? $t->to($this->device) : $t;
            })();
            $into['logits'] = $this->logitsT;
        } else {
            $into['next'] = $this->nextT;
        }
        $this->graph->computeInto($into, $inputs);
        if ($this->settle > 0) {
            // the plan the placement runs for states already in device memory can put a stage boundary a layer away from the plan made for the
            // fresh states (the memory and the moves it counts differ): the states follow it, else one would cross between devices at every step
            $this->settle--;
            $plan = $this->graph->placement();
            $moved = false;
            foreach ($this->state as $k => $t) {
                $want = isset($plan['inputs'][$k]) ? self::deviceOf($plan['inputs'][$k]['backend'], $plan['inputs'][$k]['device']) : null;
                if (($want?->name ?? 'cpu') !== ($t->buffer->device->hostAccessible ? 'cpu' : $t->buffer->device->name)) {
                    $inPlace = $this->spare !== null && $this->spare[$k] === $t;
                    $this->state[$k] = $t->to($want ?? \Buffers\CpuDevice::get());
                    if ($this->spare !== null) {
                        $this->spare[$k] = $inPlace ? $this->state[$k] : $this->spare[$k]->to($want ?? \Buffers\CpuDevice::get());
                    }
                    $moved = true;
                }
            }
            if (!$moved) {
                $this->settle = 0;
            }
        }
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $this->position += $n;
        if ($this->sampleK > 0) {
            return (int)$this->candidates()[1][0];
        }
        if ($logits) {
            return null;
        }
        return (int)($this->device ? $this->nextT->to(\Buffers\CpuDevice::get()) : $this->nextT)[0];
    }

    /** with the sampleK option: the K highest logits of the last step, best first, and their token ids (the only things that left the device). @return array{list<float>, list<int>} */
    public function candidates(): array
    {
        $h = fn(Tensor $t) => $this->device ? $t->to(\Buffers\CpuDevice::get()) : $t;
        return [$h($this->topV)->jsonSerialize()[0], $h($this->topI)->jsonSerialize()[0]];
    }

    /** the logits of the last step(…, true): a host Float32 tensor [1, vocab] */
    public function logits(): Tensor
    {
        $l = $this->logitsT ?? throw new \LogicException('No logits: call step() with $logits = true');
        return $this->device && $this->graphMode ? $l->to(\Buffers\CpuDevice::get()) : $l;
    }

    /**
     * Feeds tokens without wanting an answer: through decoder() a chunk at a time, the rest in one run (or, with a backend that compiles per shape, in
     * runs of powers of two). A chunk that does not fit in the device's memory is halved, and the smaller chunk kept.
     */
    public function feed(array $tokens): void
    {
        $i = 0;
        $n = count($tokens);
        while ($i < $n) {
            $t = min($this->chunk, $n - $i);
            if ($this->bucketed) $t = 1 << (int)floor(log($t, 2));
            try {
                $this->run(array_slice($tokens, $i, $t));
            } catch (\RuntimeException $e) {
                if ($t < 2 || !preg_match('/memory|does not fit|allocat/i', $e->getMessage())) throw $e;
                $this->chunk = intdiv($t, 2);   // (the run failed before it wrote anything)
                continue;
            }
            $i += $t;
        }
    }

    /**
     * Generates up to $maxNew tokens after $prompt (a list of token ids).
     *
     * @param array{temperature?: float, top_p?: float, top_k?: int, seed?: int, stop?: list<int>} $sampling temperature 0 (default) is greedy and stays on the device; otherwise the logits come to PHP
     * @return \Generator<int, int> the new token ids
     */
    public function generate(array $prompt, int $maxNew, array $sampling = []): \Generator
    {
        $temp = (float)($sampling['temperature'] ?? 0.0);
        $stop = $sampling['stop'] ?? [];
        $sampler = $temp > 0 ? new Sampler($temp, (float)($sampling['top_p'] ?? 1.0), (int)($sampling['top_k'] ?? 0), $sampling['seed'] ?? null) : null;
        if (!$prompt) {
            throw new \InvalidArgumentException('The prompt is empty');
        }
        if ($this->mtpK > 0) {
            if ($sampler !== null) {
                throw new \LogicException('Speculative decoding (the option mtp) is greedy: temperature 0');
            }
            yield from $this->generateSpeculative($prompt, $maxNew, $stop);
            return;
        }
        $last = array_pop($prompt);
        $this->feed($prompt);
        $next = $this->nextFrom($last, $sampler);
        for ($i = 0; $i < $maxNew; $i++) {
            yield $next;
            if (in_array($next, $stop, true) || $i + 1 === $maxNew) {
                return;
            }
            $next = $this->nextFrom($next, $sampler);
        }
    }

    private function nextFrom(int $token, ?Sampler $sampler): int
    {
        if ($sampler === null) {
            return $this->step($token);
        }
        if ($this->sampleK > 0) {
            $this->step($token);
            return $sampler->sampleCandidates(...$this->candidates());
        }
        $this->step($token, true);
        return $sampler->sample(\Skein\contiguous($this->logits())->compute());
    }
}
