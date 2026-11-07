<?php
namespace Skein\models;

use Buffers\DType;
use Skein\{Expression, Graph};
use Buffers\Tensor;
use function Skein\{cast, matmul, permute_dims, reshape, silu, softmax, sum, take, topk};

/**
 * Qwen3-MoE (Qwen3-30B-A3B ...): the Qwen3 attention of the Llama builder, and a mixture of experts for the MLP: a router (mlp.gate) picks the
 * top num_experts_per_tok of num_experts by softmax probability (in Float32, renormalised over the chosen ones when norm_topk_prob), and the
 * output is the sum of the chosen experts' SwiGLU MLPs weighted by them. The experts' weights are three tensors [experts, ...]
 * (mlp.experts.{gate,up,down}_proj: GGUF's ffn_*_exps); the chosen ones are taken from them (whole rows of a block-quantised tensor) and
 * dequantised, then multiplied as one batch.
 *
 * One token a step only: prefill() is null (a chunk would take k experts per token).
 */
class Qwen3Moe extends Llama
{
    public function prefill(int $maxLen, int $chunk, bool $embedInGraph = true): ?Graph
    {
        return null;
    }

    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        $c = $this->config;
        $k = (int)$c['num_experts_per_tok'];
        $hid = $this->hiddenSize();
        $probs = softmax(cast(reshape($this->linear($x, $p . 'gate'), [1, (int)$c['num_experts']]), DType::Float32), -1);
        [$w, $idx] = topk($probs, $k, -1);   // [1, k]
        if ($c['norm_topk_prob'] ?? true) $w = $w / sum($w, -1, true);
        $idx = reshape($idx, [$k]);
        $e = function (string $n) use ($p, $idx) {   // [k, out, in]: the chosen experts' rows of the stored tensor (block-quantised or not), then the compute dtype
            $name = $this->prefix . $p . "experts.$n.weight";
            return cast(take($this->weights->quantFormat($name) !== null ? $this->weights->quantized($name) : $this->weights->get($name), $idx, 0), $this->dtype);
        };
        $xb = reshape($x, [1, 1, $hid]);
        $a = fn($v, string $n) => $this->act($v, $this->prefix . $p . "experts.$n.weight");
        $h = silu(matmul($a($xb, 'gate_proj'), permute_dims($e('gate_proj'), [0, 2, 1]))) * matmul($a($xb, 'up_proj'), permute_dims($e('up_proj'), [0, 2, 1]));   // [k, 1, ff]
        $y = matmul($a($h, 'down_proj'), permute_dims($e('down_proj'), [0, 2, 1]));   // [k, 1, hid]
        return reshape(sum($y * reshape(cast($w, $this->dtype), [$k, 1, 1]), 0), [1, 1, $hid]);
    }
}
