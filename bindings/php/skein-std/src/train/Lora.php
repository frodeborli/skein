<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Cast, Concat, Contiguous, Expression, Input, MatMul, Permute, Reshape, Slice};
use Skein\safetensors\Weights;

/**
 * LoRA adapters (Hu et al.; PEFT's definition, dropout 0): the product y = x W^T of a targeted linear layer becomes y + (x A^T) B^T * alpha / r, with A [r, in]
 * and B [out, r] trainable (Float32) and W frozen. Set it as the model's adapter (CausalLM::$adapter); the adapters are Inputs ($inputs) with their values in
 * $values: PEFT's initialisation (`init()`: A Kaiming-uniform, B zero) or the tensors of a PEFT adapter file (`fromPeft()`, its names `base_model.model.<module>.lora_A.weight`).
 * merged() gives the base weights with the adapters added (W + B A * alpha / r), for inference without them.
 */
final class Lora
{
    /** @var array<string, Input> "lora.<module>.A" / ".B"; the layers' adapters of one kind stacked: "lora.model.layers.*.<...>.A" [layers, r, in] */
    public array $inputs = [];
    /** @var array<string, Tensor> */
    public array $values = [];
    /** @var array<string, array{int, int}> per adapted module: [in, out] */
    private array $dims = [];
    /** @var array<string, array{string, int}> per adapted module of a layer: [the stacked adapters' module name ("layers.*."), the layer] */
    private array $where = [];

    /** @var array<string, Expression> the per-layer adapters of one kind stacked in the graph (a scan over the layers without $stack) */
    private array $stacks = [];

    /**
     * @param list<string> $targets the last part of the names of the layers to adapt ("q_proj", "v_proj")
     * @param bool $stack the layers' adapters of one kind as one stacked Input (for a scan over the layers: CausalLM::$scanLayers; AdamW updates one
     *        tensor per kind). Unrolled layers compile faster with an Input per layer (the gradients of the rows of a stacked tensor add up as
     *        tensors of its whole shape).
     */
    public function __construct(public readonly Weights $weights, public readonly array $targets, public readonly int $rank = 8, public readonly float $alpha = 16.0,
        public readonly bool $stack = false)
    {
        $groups = [];
        foreach ($weights->names() as $n) {
            if (!str_ends_with($n, '.weight') || count($weights->shape($n)) !== 2) continue;
            $module = substr($n, 0, -7);
            $last = substr($module, strrpos($module, '.') + 1);
            if (!in_array($last, $targets, true)) continue;
            [$out, $in] = $weights->shape($n);
            $this->dims[$module] = [$in, $out];
            if (preg_match('/\.layers\.(\d+)\./', $module, $mm)) $groups[preg_replace('/\.layers\.\d+\./', '.layers.*.', $module, 1)][(int)$mm[1]] = $module;
            else {
                $this->inputs["lora.$module.A"] = new Input("lora.$module.A", DType::Float32, [$rank, $in]);
                $this->inputs["lora.$module.B"] = new Input("lora.$module.B", DType::Float32, [$out, $rank]);
            }
        }
        if (!$this->dims) throw new \ValueError('Lora: no linear layer named ' . implode(', ', $targets));
        foreach ($groups as $tpl => $mods) {   /* the layers' adapters stacked (a scan over the layers reads a row; AdamW updates one tensor) */
            ksort($mods);
            [$in, $out] = $this->dims[$mods[array_key_first($mods)]];
            $whole = $stack && array_keys($mods) === range(0, count($mods) - 1);
            foreach ($mods as $m) if ($this->dims[$m] !== [$in, $out]) $whole = false;
            if (!$whole) {   /* (layers of different shapes: one adapter each) */
                foreach ($mods as $m) {
                    [$i2, $o2] = $this->dims[$m];
                    $this->inputs["lora.$m.A"] = new Input("lora.$m.A", DType::Float32, [$rank, $i2]);
                    $this->inputs["lora.$m.B"] = new Input("lora.$m.B", DType::Float32, [$o2, $rank]);
                }
                continue;
            }
            $L = count($mods);
            $this->inputs["lora.$tpl.A"] = new Input("lora.$tpl.A", DType::Float32, [$L, $rank, $in]);
            $this->inputs["lora.$tpl.B"] = new Input("lora.$tpl.B", DType::Float32, [$L, $out, $rank]);
            foreach ($mods as $l => $m) $this->where[$m] = [$tpl, $l];
        }
    }

    /**
     * PEFT's initialisation: A Kaiming-uniform with a = sqrt(5) (nn.Linear's default: U(-1/sqrt(in), 1/sqrt(in))), B zero, so the adapted model starts as
     * the base model; the numbers from $rng (Philox: the same on every machine for the same seed), module by module in the weights' order
     */
    public function init(Rng $rng): void
    {
        $per = [];
        foreach ($this->dims as $module => [$in, $out]) {
            $per[$module]['A'] = \Skein\nn\init\kaiming_uniform([$this->rank, $in], $rng, sqrt(5.0));
            $per[$module]['B'] = (new \Buffers\Buffer(4 * $out * $this->rank))->view(DType::Float32, [$out, $this->rank]);
        }
        $this->values = $this->pack($per);
    }

    /** the adapters' values from a PEFT adapter file (adapter_model.safetensors): its lora_A / lora_B weights */
    public function fromPeft(string $file): void
    {
        $w = new Weights($file);
        $per = [];
        foreach ($this->dims as $module => $_) foreach (['A', 'B'] as $k) $per[$module][$k] = new Cast($w->get("base_model.model.$module.lora_$k.weight"), DType::Float32);
        $this->values = $this->pack($per);
    }

    /** per module ['A' => A, 'B' => B] as the values of $inputs (the layers' stacked) */
    public function pack(array $per): array
    {
        $vals = [];
        foreach ($this->inputs as $name => $in) {
            $k = substr($name, -1);
            $module = substr($name, 5, -2);
            if (!str_contains($module, 'layers.*.')) { $vals[$name] = (new Contiguous(new Cast($per[$module][$k], DType::Float32)))->compute(); continue; }
            $parts = [];
            for ($l = 0; $l < $in->shape[0]; $l++) $parts[] = new Reshape(new Cast($per[str_replace('layers.*.', "layers.$l.", $module)][$k], DType::Float32), [1, ...array_slice($in->shape->toArray(), 1)]);
            $vals[$name] = \Skein\internal\reference()->compute(new \Skein\Graph([new Concat($parts, 0)]))[0];
        }
        return $vals;
    }

    /** the adapters A, B of one module from $from (the Inputs, or values): a row of the stacked ones */
    private function of(string $module, array $from): array
    {
        if (!isset($this->where[$module])) return [$from["lora.$module.A"], $from["lora.$module.B"]];
        [$tpl, $l] = $this->where[$module];
        return array_map(function ($k) use ($tpl, $l, $from) {
            $s = $from["lora.$tpl.$k"];
            return new Reshape(new Slice($s, [[$l, $l + 1]]), array_slice($s->shape->toArray(), 1));
        }, ['A', 'B']);
    }

    /** per module, PEFT's tensor names: base_model.model.<module>.lora_A.weight => Tensor (Float32), from $values */
    public function peft(array $values): array
    {
        $out = [];
        foreach ($this->dims as $module => $_) {
            [$a, $b] = $this->of($module, $values);
            $g = new \Skein\Graph([new Contiguous($a), new Contiguous($b)]);
            [$out["base_model.model.$module.lora_A.weight"], $out["base_model.model.$module.lora_B.weight"]] = \Skein\internal\reference()->compute($g);
        }
        return $out;
    }

    /**
     * The adapted product of the module (CausalLM::$adapter). In a scan over the layers the module is named with "layers.*." and $row gives the
     * iteration's row of a stacked tensor.
     */
    public function __invoke(Tensor|Expression $x, string $module, Expression $y, ?\Closure $row = null): Expression
    {
        if (str_contains($module, 'layers.*.')) {
            if (!isset($this->dims[str_replace('layers.*.', 'layers.0.', $module)])) return $y;
            [$a, $b] = array_map(function ($k) use ($module, $row) {
                if (isset($this->inputs["lora.$module.$k"])) return $row($this->inputs["lora.$module.$k"]);
                if (!isset($this->stacks["$module.$k"])) {   /* (an Input per layer: stacked in the graph, small) */
                    $parts = [];
                    for ($l = 0; isset($this->dims[$m = str_replace('layers.*.', "layers.$l.", $module)]); $l++) $parts[] = new Reshape($this->inputs["lora.$m.$k"], [1, ...$this->inputs["lora.$m.$k"]->shape->toArray()]);
                    $this->stacks["$module.$k"] = new Concat($parts, 0);
                }
                return $row($this->stacks["$module.$k"]);
            }, ['A', 'B']);
        } else {
            if (!isset($this->dims[$module])) return $y;
            [$a, $b] = $this->of($module, $this->inputs);
        }
        $xa = new MatMul(new Cast($x, DType::Float32), new Permute($a, [1, 0]));
        $d = new MatMul($xa, new Permute($b, [1, 0])) * ($this->alpha / $this->rank);
        return $y + new Cast($d, $y->dtype);
    }

    /**
     * The adapted base weights, W + B A * alpha / r (in W's dtype), computed on the host from $values: name => Tensor, for a model without the adapter
     * (Weights::withTensors()).
     */
    public function merged(array $values): array
    {
        $out = [];
        foreach ($this->dims as $module => $_) {
            $w = $this->weights->get("$module.weight");
            [$a, $b] = $this->of($module, $values);
            $delta = new MatMul($b, $a) * ($this->alpha / $this->rank);
            $g = new \Skein\Graph([new Cast(new Cast($w, DType::Float32) + $delta, $w->dtype)]);
            $out["$module.weight"] = \Skein\internal\reference()->compute($g)[0];
        }
        return $out;
    }
}
