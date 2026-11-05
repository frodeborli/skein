<?php
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\Graph;

/**
 * Runs a model one token at a time: owns the state tensors (key/value caches, recurrent states) and the fixed input tensors of the step graph, and writes every step's new state over the
 * old one with computeInto() (no allocation per token). With the CUDA graph option the whole step is replayed from a captured graph: the state, the inputs and the outputs then live in GPU
 * memory at fixed addresses, and only the next token id (or the logits, when sampling) comes back.
 *
 * Options: backend ('onnxruntime' by default when it is there), providers (['cuda', 'cpu']), cuda_graph (bool), embedInGraph (false: the embedding row is looked up on the host and given to the
 * graph, which keeps the embedding table out of GPU memory), session_dir (default: sessions/ in the cache directory, '' to turn it off: weights that are mapped files are handed to onnxruntime as files, not as memory it copies), sampleK (K > 0: the graph also picks the K highest logits on the device, and greedy and sampled decoding both use them: only K numbers
 * and K token ids come back per token; sampling is then limited to the K most likely tokens), prefillChunk (N > 1: the prompt goes through the model N tokens at a time in a second graph, where the model has one: much faster
 * than token by token, but it is a second session, so on a GPU the weights are uploaded twice), threads, and any other option of withBackend().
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
    private bool $embedInGraph;
    private bool $graphMode;
    private ?Graph $embedGraph = null;
    private ?Graph $prefillGraph = null;
    private int $chunk = 0;
    private ?Tensor $tokensC = null;
    private ?Tensor $embedsC = null;

    public function __construct(public readonly CausalLM $model, public readonly int $maxLen = 2048, array $options = [])
    {
        $backend = $options['backend'] ?? (isset(\Skein\backends()['onnxruntime']) ? 'onnxruntime' : 'reference');
        $this->embedInGraph = $options['embedInGraph'] ?? true;
        $this->graphMode = (bool)($options['cuda_graph'] ?? false);
        $providers = $options['providers'] ?? ['cpu'];
        if ($providers[0] !== 'cpu' && str_starts_with($providers[0], 'cuda')) {
            $this->device = new \Skein\onnx\CudaDevice((int)(explode(':', $providers[0])[1] ?? 0));
        }
        $opts = array_diff_key($options, ['backend' => 1, 'embedInGraph' => 1, 'prefillChunk' => 1, 'sampleK' => 1]);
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
        $stateDev = [];   // per state: the device it lives on (null: host memory)
        if (isset($opts['devices'])) {
            // placement: every state lives on the device of the stage that reads it and is updated in place there (no state crosses between host and device per step);
            // CUDA graphs only for a plan of one stage on a GPU (stages of a split take activations that move every step)
            $step = $model->step($maxLen, $this->embedInGraph, $this->sampleK);
            $this->graph = $step->withBackend($options['backend'] ?? 'auto', array_diff_key($opts, ['cuda_graph' => 1]));
            $this->state = $model->newState($maxLen);   // the plan for the tensors the runs will take
            $planInputs = ['position' => self::scalar(0)] + $this->state + ($this->embedInGraph ? ['token' => self::scalar(0)] : []);
            $plan = $this->graph->placement($planInputs);
            $at = fn(array $i) => self::deviceOf($i['backend'], $i['device']);
            foreach (array_keys($model->newState(1)) as $k) {
                $stateDev[$k] = isset($plan['inputs'][$k]) ? $at($plan['inputs'][$k]) : null;
            }
            $one = count($plan['stages']) === 1 ? $at($plan['stages'][0]) : null;
            $this->device = $one;   // the small inputs and outputs: on the device of a one-stage plan, else in host memory
            if ($this->graphMode && $one !== null) {
                $this->graph = $step->withBackend($options['backend'] ?? 'auto', $opts);
            } else {
                $this->graphMode = false;
            }
        } else {
            $this->graph = $model->step($maxLen, $this->embedInGraph, $this->sampleK)->withBackend($backend, $backend === 'reference' ? [] : $opts);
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
        $chunk = (int)($options['prefillChunk'] ?? 0);
        if ($chunk > 1 && ($pg = $model->prefill($maxLen, $chunk, $this->embedInGraph)) !== null) {
            $this->chunk = $chunk;
            $this->prefillGraph = $pg->withBackend($backend, $backend === 'reference' ? [] : $opts);
            $this->tokensC = $dev(self::scalar(0, $chunk));
            if (!$this->embedInGraph) {
                $this->embedsC = $dev((new Buffer($chunk * $model->hiddenSize() * $model->dtype->byteSize()))->view($model->dtype, [1, $chunk, $model->hiddenSize()]));
            }
        }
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
        return null;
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
        if ($this->position >= $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full");
        }
        $this->put($this->positionT, self::scalar($this->position));
        $inputs = ['position' => $this->positionT] + $this->state;
        if ($this->embedInGraph) {
            $this->put($this->tokenT, self::scalar($token));
            $inputs['token'] = $this->tokenT;
        } else {
            $this->put($this->embedsT, $this->embedRow($token));
            $inputs['embeds'] = $this->embedsT;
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
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $this->position++;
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

    /** feeds tokens without wanting an answer: whole chunks through the prefill graph when there is one, the rest one at a time */
    public function feed(array $tokens): void
    {
        $i = 0;
        $n = count($tokens);
        while ($this->prefillGraph !== null && $n - $i >= $this->chunk) {
            $this->chunkStep(array_slice($tokens, $i, $this->chunk));
            $i += $this->chunk;
        }
        for (; $i < $n; $i++) {
            $this->step($tokens[$i]);
        }
    }

    private function chunkStep(array $tokens): void
    {
        if ($this->position + $this->chunk > $this->maxLen) {
            throw new \OverflowException("The context of {$this->maxLen} tokens is full");
        }
        $this->put($this->positionT, self::scalar($this->position));
        $inputs = ['position' => $this->positionT] + $this->state;
        if ($this->embedInGraph) {
            $this->put($this->tokensC, Buffer::fromString(pack('q*', ...$tokens))->view(DType::Int64, [$this->chunk]));
            $inputs['tokens'] = $this->tokensC;
        } else {
            $rows = [];
            foreach ($tokens as $t) {
                $rows[] = $this->embedRow($t);
            }
            $this->put($this->embedsC, \Skein\reshape(\Skein\concat($rows, 1), [1, $this->chunk, $this->model->hiddenSize()])->compute());
            $inputs['embeds'] = $this->embedsC;
        }
        $into = [];
        foreach (($this->spare ?? $this->state) as $k => $t) {
            $into["out.$k"] = $t;
        }
        $this->prefillGraph->computeInto($into, $inputs);
        if ($this->spare !== null) {
            [$this->state, $this->spare] = [$this->spare, $this->state];
        }
        $this->position += $this->chunk;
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
