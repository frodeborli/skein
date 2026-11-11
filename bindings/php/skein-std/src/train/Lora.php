<?php
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Expression, Input};
use Skein\safetensors\Weights;
use function Skein\{cast, matmul, permute_dims};

/**
 * LoRA adapters (Hu et al.; PEFT's definition, dropout 0): the product y = x W^T of a targeted linear layer becomes y + (x A^T) B^T * alpha / r, with A [r, in]
 * and B [out, r] trainable (Float32) and W frozen. Set it as the model's adapter (CausalLM::$adapter); the adapters are Inputs ($inputs) with their values in
 * $values: PEFT's initialisation (A Kaiming-uniform, B zero) or the tensors of a PEFT adapter file (`fromPeft()`, its names `base_model.model.<module>.lora_A.weight`).
 * merged() gives the base weights with the adapters added (W + B A * alpha / r), for inference without them.
 */
final class Lora
{
    /** @var array<string, Input> "lora.<module>.A" / ".B" */
    public array $inputs = [];
    /** @var array<string, Tensor> */
    public array $values = [];
    /** @var array<string, array{int, int}> per adapted module: [in, out] */
    private array $dims = [];

    /**
     * @param list<string> $targets the last part of the names of the layers to adapt ("q_proj", "v_proj")
     * @param ?array<string, Tensor> $init the values by input name (else zeros: give them)
     */
    public function __construct(public readonly Weights $weights, public readonly array $targets, public readonly int $rank = 8, public readonly float $alpha = 16.0)
    {
        foreach ($weights->names() as $n) {
            if (!str_ends_with($n, '.weight') || count($weights->shape($n)) !== 2) continue;
            $module = substr($n, 0, -7);
            $last = substr($module, strrpos($module, '.') + 1);
            if (!in_array($last, $targets, true)) continue;
            [$out, $in] = $weights->shape($n);
            $this->dims[$module] = [$in, $out];
            $this->inputs["lora.$module.A"] = new Input("lora.$module.A", DType::Float32, [$rank, $in]);
            $this->inputs["lora.$module.B"] = new Input("lora.$module.B", DType::Float32, [$out, $rank]);
        }
        if (!$this->dims) throw new \ValueError('Lora: no linear layer named ' . implode(', ', $targets));
    }

    /** the adapters' values from a PEFT adapter file (adapter_model.safetensors): its lora_A / lora_B weights */
    public function fromPeft(string $file): void
    {
        $w = new Weights($file);
        foreach ($this->dims as $module => $_) {
            foreach (['A', 'B'] as $k) {
                $t = $w->get("base_model.model.$module.lora_$k.weight");
                $this->values["lora.$module.$k"] = \Skein\contiguous(cast($t, DType::Float32))->compute();
            }
        }
    }

    /** the adapted product of the module (CausalLM::$adapter) */
    public function __invoke(Tensor|Expression $x, string $module, Expression $y): Expression
    {
        if (!isset($this->dims[$module])) return $y;
        $xa = matmul(cast($x, DType::Float32), permute_dims($this->inputs["lora.$module.A"], [1, 0]));
        $d = matmul($xa, permute_dims($this->inputs["lora.$module.B"], [1, 0])) * ($this->alpha / $this->rank);
        return $y + cast($d, $y->dtype);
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
            $delta = matmul($values["lora.$module.B"], $values["lora.$module.A"]) * ($this->alpha / $this->rank);
            $g = new \Skein\Graph([cast(cast($w, DType::Float32) + $delta, $w->dtype)]);
            $out["$module.weight"] = $g->withBackend('reference')->compute([])[0];
        }
        return $out;
    }
}
