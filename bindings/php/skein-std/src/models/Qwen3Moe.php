<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{BroadcastTo, Cast, Expression, Graph, MatMul, Permute, Reshape, Silu, Softmax, Sum, Take, Topk};
use Buffers\Tensor;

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
        $probs = new Softmax(new Cast(new Reshape($this->linear($x, $p . 'gate'), [$b, $t, (int)$c['num_experts']]), DType::Float32), -1);   // [B, T, experts]
        [$w, $idx] = (fn($t) => [$t, $t->indices])(new Topk($probs, $k, -1));   // [B, T, k]
        if ($c['norm_topk_prob'] ?? true) $w = $w / new Sum($w, -1, true);
        $idx = new Reshape($idx, [$b, -1]);
        $e = function (string $n) use ($p, $idx) {   // [B, T * k, out, in]: the chosen experts' rows of the stored tensor (block-quantised or not), then the compute dtype
            $name = $this->prefix . $p . "experts.$n.weight";
            return new Cast(new Take($this->weights->quantFormat($name) !== null || $this->weights->layout($name) !== null ? $this->weights->quantized($name) : $this->weights->get($name), $idx, 0), $this->dtype);
        };
        $xb = new Reshape(new BroadcastTo(new Reshape($x, [$b, $t, 1, $hid]), [$b, $t, $k, $hid]), [$b, -1, 1, $hid]);   // each token's activation, once per chosen expert
        $a = fn($v, string $n) => $this->act($v, $this->prefix . $p . "experts.$n.weight");
        $h = new Silu(new MatMul($a($xb, 'gate_proj'), new Permute($e('gate_proj'), [0, 1, 3, 2]))) * new MatMul($a($xb, 'up_proj'), new Permute($e('up_proj'), [0, 1, 3, 2]));   // [B, T * k, 1, ff]
        $y = new MatMul($a($h, 'down_proj'), new Permute($e('down_proj'), [0, 1, 3, 2]));   // [B, T * k, 1, hid]
        return new Sum(new Reshape($y, [$b, $t, $k, $hid]) * new Reshape(new Cast($w, $this->dtype), [$b, $t, $k, 1]), 2);   // [B, T, hid]
    }
}
