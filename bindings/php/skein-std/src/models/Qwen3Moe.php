<?php
namespace Skein\models;

use Buffers\DType;
use Skein\{Expression, Graph};
use Buffers\Tensor;
use function Skein\{broadcast_to, cast, matmul, permute_dims, reshape, silu, softmax, sum, take, topk};

/**
 * Qwen3-MoE (Qwen3-30B-A3B ...): the Qwen3 attention of the Llama builder, and a mixture of experts for the MLP: a router (mlp.gate) picks the
 * top num_experts_per_tok of num_experts by softmax probability (in Float32, renormalised over the chosen ones when norm_topk_prob), and the
 * output is the sum of the chosen experts' SwiGLU MLPs weighted by them. The experts' weights are three tensors [experts, ...]
 * (mlp.experts.{gate,up,down}_proj: GGUF's ffn_*_exps); the chosen ones are taken from them (whole rows of a block-quantised tensor) and
 * dequantised, then multiplied as one batch.
 *
 * B rows of T tokens at once: each token's k experts are rows of the [B, T * k] chosen, each multiplied by its token's activation (ggml: one MUL_MAT_ID).
 */
class Qwen3Moe extends Llama
{
    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        $c = $this->config;
        $k = (int)$c['num_experts_per_tok'];
        $hid = $this->hiddenSize();
        [$b, $t] = [$x->shape[0], $x->shape[1]];   // [B, T, hid]: B and T ints or symbolic (the batch form: B rows of a slot pool)
        $probs = softmax(cast(reshape($this->linear($x, $p . 'gate'), [$b, $t, (int)$c['num_experts']]), DType::Float32), -1);   // [B, T, experts]
        [$w, $idx] = topk($probs, $k, -1);   // [B, T, k]
        if ($c['norm_topk_prob'] ?? true) $w = $w / sum($w, -1, true);
        $idx = reshape($idx, [$b, -1]);
        $e = function (string $n) use ($p, $idx) {   // [B, T * k, out, in]: the chosen experts' rows of the stored tensor (block-quantised or not), then the compute dtype
            $name = $this->prefix . $p . "experts.$n.weight";
            return cast(take($this->weights->quantFormat($name) !== null || $this->weights->layout($name) !== null ? $this->weights->quantized($name) : $this->weights->get($name), $idx, 0), $this->dtype);
        };
        $xb = reshape(broadcast_to(reshape($x, [$b, $t, 1, $hid]), [$b, $t, $k, $hid]), [$b, -1, 1, $hid]);   // each token's activation, once per chosen expert
        $a = fn($v, string $n) => $this->act($v, $this->prefix . $p . "experts.$n.weight");
        $h = silu(matmul($a($xb, 'gate_proj'), permute_dims($e('gate_proj'), [0, 1, 3, 2]))) * matmul($a($xb, 'up_proj'), permute_dims($e('up_proj'), [0, 1, 3, 2]));   // [B, T * k, 1, ff]
        $y = matmul($a($h, 'down_proj'), permute_dims($e('down_proj'), [0, 1, 3, 2]));   // [B, T * k, 1, hid]
        return sum(reshape($y, [$b, $t, $k, $hid]) * reshape(cast($w, $this->dtype), [$b, $t, $k, 1]), 2);   // [B, T, hid]
    }
}
