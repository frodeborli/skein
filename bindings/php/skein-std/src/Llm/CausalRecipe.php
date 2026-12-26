<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\Llm;

use Buffers\{DType, Tensor};
use Skein\{Graph, Input};

/**
 * (round 94) The host side of a language model written as a recipe (models/llm/*.skein), shared by every such facade. The recipe exports
 * states(cfg, cap, pool, kvDtype, stateDtype) (a record of the state pools, one per layer: conv.<l>, k.<l> ..., each [pool, ...]) and
 * decoder(cfg) => (tokens: i64[b, t], positions: i64[b], slots: i64[b], w, state) => { logits, next, out } (continuous batching: b rows in
 * slots of the pools); `out` holds the same pools with the rows written. Each pool is a tensor of its own, as skein-std's model classes keep
 * them, so a backend updates it in place (ggml-cuda's slot kernels).
 *
 * step() is one graph of that function: for b rows of t tokens, or (round 95) for run-time sizes ('batch', 'seq'), one graph for every
 * shape, which skein-std's Generator runs (Skein\models\CausalLM::withRecipe()).
 */
abstract class CausalRecipe extends \Skein\Recipe
{
    /** the dtype of the key/value caches (null: the weights') and of the recurrent states */
    public readonly DType $cacheDtype;
    public DType $stateDtype = DType::Float32;

    /** (cleanup round 1) no numerics: a product's Q8_1 activation is libskein's, from the setting 'numerics' of the graph it is added with */
    public function __construct(\Skein\safetensors\Weights $weights, array $config, DType $weightDtype = DType::Float32, ?DType $cacheDtype = null)
    {
        parent::__construct($weights, $config, $weightDtype);
        $this->cacheDtype = $cacheDtype ?? $weightDtype;
        $this->checks = false;   // (the host's token ids and slots: a decode loop keeps them in bounds and the slots distinct, as the model classes assume)
    }

    /** @return array<string, \Skein\Expression> the state pools for $pool sequences of up to $cap positions (zeros) */
    abstract public function states(int $cap, int $pool, mixed $kvDtype, mixed $stateDtype): array;

    /** @var array<string, array{DType, list<int>}> per cap and pool */
    private array $specs = [];

    /** @return array<string, array{DType, list<int>}> the state pools' dtypes and shapes, one per layer (Qwen3.5: conv.<l>, ssm.<l>, k.<l>, v.<l>) */
    public function stateSpec(int $cap, int $pool): array
    {
        if (isset($this->specs["$cap/$pool"])) return $this->specs["$cap/$pool"];
        $spec = [];
        foreach ($this->states($cap, $pool, $this->cacheDtype, $this->stateDtype) as $name => $e) $spec[$name] = [$e->dtype, $e->shape->toArray()];
        return $this->specs["$cap/$pool"] = $spec;
    }

    /** @return array<string, Tensor> new state pools (zeros) */
    public function newState(int $cap, int $pool): array
    {
        $out = [];
        foreach ($this->stateSpec($cap, $pool) as $k => [$dt, $shape]) $out[$k] = (new \Skein\Full($shape, 0.0, $dt))->compute();
        return $out;
    }

    /**
     * The decoder for $rows rows of $t tokens over pools of $pool sequences of $cap positions: inputs tokens Int64 [rows, t], positions and slots
     * Int64 [rows] and the pools by their names (stateSpec()); outputs logits [rows, vocab], next Int64 [rows] and out.<pool> (to be written
     * back in place: computeInto() with the pool as its destination). (round 95) $rows and $t may be names of run-time sizes ('batch', 'seq',
     * as skein-std's model classes name them): one graph for every number of rows and tokens, its sizes bound when it is computed.
     */
    public function step(int|string $rows, int|string $t, int $cap, int $pool): Graph
    {
        $state = [];
        foreach ($this->stateSpec($cap, $pool) as $k => [$dt, $shape]) $state[$k] = new Input($k, $dt, $shape);
        return new Graph($this->decoder(new Input('tokens', DType::Int64, [$rows, $t]), new Input('positions', DType::Int64, [$rows]), new Input('slots', DType::Int64, [$rows]), $state));
    }

    /**
     * (compiler 4, item 1+4) The flat token batch's step (the recipe's optional flatDecoder(cfg)): every sequence's tokens in one row, `tokens` and
     * `tpos` Int64 [1, tokens] (each token's position), and per sequence of $rows `positions`, `slots` and `last` Int64 [$rows], `starts` Int64
     * [$rows + 1]; the pools by their names. Outputs logits [$rows, vocab], next [$rows] and out.<pool>. One graph for every number of tokens.
     */
    public function flatStep(int $rows, int $cap, int $pool): Graph
    {
        if (!$this->hasFlat()) throw new \LogicException(static::class . ': the recipe has no flatDecoder (the flat token batch)');
        $state = [];
        foreach ($this->stateSpec($cap, $pool) as $k => [$dt, $shape]) $state[$k] = new Input($k, $dt, $shape);
        $i = fn(string $n, array $shape) => new Input($n, DType::Int64, $shape);
        return new Graph($this->flatDecoder($i('tokens', [1, 'tokens']), $i('tpos', [1, 'tokens']), $i('positions', [$rows]), $i('slots', [$rows]), $i('starts', [$rows + 1]), $i('last', [$rows]), $state));
    }

    /** (compiler 4, item 1+4) whether the recipe has the flat token batch's step (flatDecoder(cfg)) */
    public function hasFlat(): bool
    {
        return method_exists($this, 'flatDecoder');
    }

    /**
     * (archs round 11) What the recipe's decoder became, for a host to read: its standard-library calls that libskein turned into named operations
     * (a backend has a kernel for those: rmsNorm, rope, attentionSlots, gatedDeltaRule ...) with how many times each, and the build's other notes
     * (loops run element by element, parts of a computation read or skipped). A recipe that writes out what a named operation would do shows as
     * fewer named operations; its time is in the primitives a backend runs one by one.
     *
     * @return array{named: array<string, int>, notes: list<string>}
     */
    public function explain(bool $flat = false): array
    {
        $this->explaining = true;
        $this->explained = [];
        try { $flat ? $this->flatStep(2, 16, 3) : $this->step('batch', 'seq', 16, 1); }   // ($flat: the flat token batch's step, compiler 4)
        finally { $this->explaining = false; }
        $named = $notes = [];
        foreach ($this->explained as $msg) {
            foreach (explode('; ', $msg) as $part) {
                if (preg_match('/^(?:built; )?the standard library\'s calls that became libskein\'s named operations: (.*)$/', $part, $m)) {
                    preg_match_all('/(\w+) (\d+)/', $m[1], $all, PREG_SET_ORDER);
                    foreach ($all as [, $n, $c]) $named[$n] = ($named[$n] ?? 0) + (int)$c;
                } elseif ($part !== 'built') $notes[] = $part;
            }
        }
        ksort($named);
        return ['named' => $named, 'notes' => $notes];
    }
}
