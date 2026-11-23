<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\Llm;

use Buffers\{DType, Tensor};
use Skein\{Graph, Input};

/**
 * (round 94) The host side of a language model written as a recipe (models/llm/*.skein), shared by every such facade. The recipe exports
 * states(cfg, cap, pool, kvDtype, stateDtype) (each kind of state pool stacked over the layers of that kind: [layers, pool, ...]) and
 * decoder(cfg) => (tokens: i64[b, t], positions: i64[b], slots: i64[b], w, state) => { logits, next, out } (continuous batching: b rows in
 * slots of the pools). `state` holds one pool per layer, <kind>.<i> (conv.0, k.3); `out` the same pools with the rows written. Each pool is a
 * tensor of its own, as skein-std's model classes keep them, so a backend updates it in place (ggml-cuda's slot kernels).
 *
 * step() is one graph of that function for b rows of t tokens: SkeinLang builds with sizes known when building, so each shape is its own graph
 * (a prefill, the decode step); skein-std's Generator, which runs one graph whose rows and tokens are symbolic, cannot run it yet (STATUS round
 * 94, "SkeinLang limits": run-time sizes).
 */
abstract class CausalRecipe extends \Skein\Recipe
{
    /** the dtype of the key/value caches (null: the weights') and of the recurrent states */
    public readonly DType $cacheDtype;
    public DType $stateDtype = DType::Float32;

    /** $numerics: as skein-std's model classes take it (CausalLM): 'exact', or 'llama.cpp' / 'auto' / 'mixed' (Q8_1 activations of the GGUF products) */
    public function __construct(\Skein\safetensors\Weights $weights, array $config, DType $weightDtype = DType::Float32, ?DType $cacheDtype = null, string $numerics = 'exact')
    {
        parent::__construct($weights, $config, $weightDtype);
        $this->numerics = $numerics;
        $this->cacheDtype = $cacheDtype ?? $weightDtype;
        $this->checks = false;   // (the host's token ids and slots: a decode loop keeps them in bounds and the slots distinct, as the model classes assume)
    }

    /** @return array<string, \Skein\Expression> the state pools for $pool sequences of up to $cap positions (zeros) */
    abstract public function states(int $cap, int $pool, mixed $kvDtype, mixed $stateDtype): array;

    /** @var array<string, array{DType, list<int>}> per cap and pool */
    private array $specs = [];

    /** @return array<string, array{DType, list<int>}> the state pools' dtypes and shapes, one per layer: <kind>.<i> */
    public function stateSpec(int $cap, int $pool): array
    {
        if (isset($this->specs["$cap/$pool"])) return $this->specs["$cap/$pool"];
        $spec = [];
        foreach ($this->states($cap, $pool, $this->cacheDtype, $this->stateDtype) as $kind => $e) {
            [$n, $shape] = [$e->shape[0], array_slice($e->shape->toArray(), 1)];
            for ($i = 0; $i < $n; $i++) $spec["$kind.$i"] = [$e->dtype, $shape];
        }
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
     * back in place: computeInto() with the pool as its destination).
     */
    public function step(int $rows, int $t, int $cap, int $pool): Graph
    {
        $state = [];
        foreach ($this->stateSpec($cap, $pool) as $k => [$dt, $shape]) $state[$k] = new Input($k, $dt, $shape);
        return new Graph($this->decoder(new Input('tokens', DType::Int64, [$rows, $t]), new Input('positions', DType::Int64, [$rows]), new Input('slots', DType::Int64, [$rows]), $state));
    }
}
