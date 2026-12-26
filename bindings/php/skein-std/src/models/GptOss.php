<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, AttentionKv, Cast, Clamp, Expression, Graph, Input, MatMul, Permute, Reshape, RmsNorm, Rope, Sigmoid, Softmax, Sum, Take, Topk};
use Buffers\Tensor;

/**
 * gpt-oss (20b, 120b): the Llama layers with biases on the query, key, value and output products, a learned sink logit per query head in
 * the attention's softmax (AttentionKv's $sinks), a sliding window of `sliding_window` keys on every other layer (the even ones) and YaRN rotary
 * scaling (rope_freq_factors(), rope_attn_factor()); the MLP a mixture of experts: the router's logits (with a bias) give the top
 * num_experts_per_tok experts, their weights the softmax of those logits alone; an expert's gate and up products (biases) are clamped, g = min(gate, 7), u =
 * clamp(up, -7, 7), and h = g * sigmoid(1.702 g) * (u + 1) (llama.cpp's SWIGLU_OAI), then the down product (bias). The experts are
 * MXFP4 blocks in the GGUF files, read as they are (Take of whole expert rows, then the product with the dequantised block rows: ggml's MUL_MAT_ID).
 * Weights under the Hugging Face names of the Llama builder, with self_attn.sinks.weight and mlp.{gate,experts.{gate,up,down}_proj}.bias.
 */
class GptOss extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    private function cfg(string $k, mixed $d = null): mixed { return $this->config[$k] ?? $d; }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape((int)$this->cfg('num_key_value_heads'), $maxLen, (int)$this->cfg('head_dim'))];
            $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape((int)$this->cfg('num_key_value_heads'), $maxLen, (int)$this->cfg('head_dim'))];
        }
        return $spec;
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        return $this->build($maxLen, $embedInGraph, $sampleK, $slots);
    }

    /** (compiler 4, item 1+4) the flat token batch: Llama::flatDecoder()'s inputs and results */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, true, $sampleK, $pool, $rows);
    }

    /** the chosen experts' rows of an expert weight (block-quantised or not) [B, T * k, out, in], or of a bias [B, T * k, out] */
    private function chosen(string $name, Expression $idx): Expression
    {
        $full = $this->prefix . $name;
        $w = $this->weights->quantFormat($full) !== null || $this->weights->layout($full) !== null ? $this->weights->quantized($full) : $this->weights->get($full);
        return new Cast(new Take($w, $idx, 0), $this->dtype);
    }

    /** the mixture of experts of layer $p ("layers.N.mlp."): x [B, T, hidden] */
    private function experts(Tensor|Expression $x, string $p): Expression
    {
        $c = $this->config;
        $k = (int)$c['num_experts_per_tok'];
        $hid = $this->hiddenSize();
        [$b, $t] = [$x->shape[0], $x->shape[1]];
        $logits = new Cast(new Reshape($this->linear($x, $p . 'gate'), [$b, $t, (int)$c['num_experts']]), DType::Float32);   // the router, with its bias
        $top = new Topk($logits, $k, -1);   // the experts of the largest logits; their weights the softmax of those logits only
        $w = new Softmax($top->values, -1);   // [B, T, k]
        $idx = new Reshape($top->indices, [$b, -1]);
        $ff = (int)$c['moe_intermediate_size'];
        $xb = new Reshape(new \Skein\BroadcastTo(new Reshape($x, [$b, $t, 1, $hid]), [$b, $t, $k, $hid]), [$b, -1, 1, $hid]);   // each token's activation, once per chosen expert
        $product = function ($v, string $n, int $out) use ($p, $idx, $b) {   // [B, T * k, 1, out]: the expert's product with its bias
            $y = new MatMul($this->act($v, $this->prefix . $p . "experts.$n.weight"), new Permute($this->chosen($p . "experts.$n.weight", $idx), [0, 1, 3, 2]));
            return $y + new Reshape($this->chosen($p . "experts.$n.bias", $idx), [$b, -1, 1, $out]);
        };
        $g = new Clamp($product($xb, 'gate_proj', $ff), null, 7.0);
        $u = new Clamp($product($xb, 'up_proj', $ff), -7.0, 7.0);
        $h = $g * new Sigmoid($g * 1.702) * ($u + 1.0);
        $y = $product($h, 'down_proj', $hid);   // [B, T * k, 1, hidden]
        return new Sum(new Reshape($y, [$b, $t, $k, $hid]) * new Reshape(new Cast($w, $this->dtype), [$b, $t, $k, 1]), 2);
    }

    /** T symbolic: the logits of the last token. $slots > 0: the batch form over slot pools (CausalLM::decoder()); $flat > 0: the flat token
     * batch of $flat sequences over pools of $slots rows */
    private function build(int $maxLen, bool $embedInGraph, int $sampleK, int $slots, int $flat = 0): Graph
    {
        $c = $this->config;
        $eps = (float)$this->cfg('rms_norm_eps', 1e-5);
        $h = (int)$c['num_attention_heads'];
        $hk = (int)$c['num_key_value_heads'];
        $d = (int)$c['head_dim'];
        $hid = $this->hiddenSize();
        $window = (int)$this->cfg('sliding_window', 0);
        $theta = (float)$this->cfg('rope_theta', 150000.0);
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, castBeforeScale: true);
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$flat ?: ($slots ? 'batch' : 1)]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, [$flat ?: 'batch']) : null;
        $startsIn = $flat ? new Input('starts', DType::Int64, [$flat + 1]) : null;
        $b = 1;
        if ($flat) {   // (the flat token batch: one row of every sequence's tokens)
            $token = new Input('tokens', DType::Int64, [1, 'tokens']);
            $t = $token->shape[1];
            $x = $this->embedding($token);   // [1, N, hidden]
        } elseif ($embedInGraph && $slots) {
            $token = new Input('tokens', DType::Int64, ['batch', 'seq']);
            [$b, $t] = [$token->shape[0], $token->shape[1]];
            $x = $this->embedding($token);   // [B, T, hidden]
        } elseif ($embedInGraph) {
            $token = new Input('tokens', DType::Int64, ['seq']);
            $t = $token->shape[0];
            $x = new Reshape($this->embedding($token), [1, $t, $hid]);
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, 'seq', $hid]);
            if ($slots) $b = $x->shape[0];
            $t = $x->shape[1];
        }
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;   // a pool: one row per slot
            $state[$name] = new Input($name, $dt, $shape);
        }
        $positions = $flat ? new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t])   // each token's own position, [1, 1, N]
            : ($slots ? new Reshape(new Reshape($position, [$b, 1]) + new Arange(0, $t), [$b, 1, $t])   // per row, [B, 1, T]
            : new Reshape($position, [1]) + new Arange(0, $t));   // [T]
        $scaling = [];
        if ($ff = rope_freq_factors($d, $theta, $this->cfg('rope_scaling'))) $scaling['freq_factors'] = $ff;
        if (($af = rope_attn_factor($c)) != 1.0) $scaling['attn_factor'] = $af;
        $out = [];
        for ($l = 0; $l < (int)$c['num_hidden_layers']; $l++) {
            $p = "layers.$l.";
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            $q = new Reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]);
            $k = new Reshape($this->linear($n, $p . 'self_attn.k_proj'), [$b, $t, $hk, $d]);
            $v = $this->linear($n, $p . 'self_attn.v_proj');
            $q = new Reshape(new Permute(new Rope(new Permute($q, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $h * $d]);
            $k = new Reshape(new Permute(new Rope(new Permute($k, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $hk * $d]);
            $sinks = new Cast($this->w($p . 'self_attn.sinks.weight'), DType::Float32);
            $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk,
                null, $l % 2 === 0 ? $window : 0, $this->cacheLayout, $slotsIn, sinks: $sinks, starts: $startsIn);
            [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
            $x = $x + $this->label($this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj'), $l, 'attn');
            $n = $this->label($norm($x, $p . 'post_attention_layernorm.weight'), $l, 'mlp_norm');
            $x = $this->label($x + $this->label($this->experts($n, $p . 'mlp.'), $l, 'mlp'), $l, 'out');
        }
        if ($flat) {   // each sequence's last token: [R, hidden]
            $x = new \Skein\Take(new Reshape($x, [$t, $hid]), new Input('last', DType::Int64, [$flat]), 0);
            $t = $flat;
        } else {
            $x = new \Skein\Take($x, new Reshape($t - 1, [1]), 1);   // the last token (of each row)
            $t = $b;
        }
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32);
        $logits = \Skein\tap($logits, 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
