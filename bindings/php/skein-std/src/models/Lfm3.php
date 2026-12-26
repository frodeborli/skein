<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, AttentionKv, Cast, CausalConv1d, Equal, Graph, Input, MatMul, Permute, Reshape, RmsNorm, Rope, SetRows, Sigmoid, Silu, Slice, Take, Topk, Where};

/**
 * LFM3 (Liquid AI, text): layers of two kinds. Most are short-convolution blocks: in_proj gives b, c, x (hidden each); b * x goes through a causal depthwise convolution of
 * conv_L_cache taps (its last conv_L_cache - 1 inputs are the layer's state), times c, then out_proj. The others (head_count_kv > 0) are grouped query attention with query
 * and key RMS norms, rotary embeddings (NEOX), a sigmoid gate per head on the attention output (attn_gate), and a sliding window (layer_sliding) or global attention; the
 * global layers rotate with the file's rope_freqs as frequency divisors at rope_theta, the sliding ones at rope_local_base_freq. Every layer has Gemma's four norms (the
 * sublayers' outputs normalised before they are added) and a SwiGLU MLP. Plain RMSNorm weights, tied head.
 */
class Lfm3 extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    private function cfg(string $k, mixed $d = null): mixed { return $this->config[$k] ?? $d; }

    private function isAttention(int $l): bool { return $this->cfg('layer_kv_heads')[$l] > 0; }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        $d = (int)$this->cfg('head_dim');
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            if ($this->isAttention($l)) {
                $hk = (int)$this->cfg('layer_kv_heads')[$l];
                $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
                $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
            } else {
                $spec["conv.$l"] = [$this->dtype, [1, $this->hiddenSize(), (int)$this->cfg('conv_L_cache') - 1]];
            }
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

    /** $slots > 0: the batch form over slot pools; $flat > 0: the flat token batch of $flat sequences over pools of $slots rows */
    private function build(int $maxLen, bool $embedInGraph, int $sampleK, int $slots, int $flat = 0): Graph
    {
        $eps = (float)$this->cfg('rms_norm_eps', 1e-6);
        $h = (int)$this->cfg('num_attention_heads');
        $hid = $this->hiddenSize();
        $nl = (int)$this->cfg('num_hidden_layers');
        $d = (int)$this->cfg('head_dim');
        $window = (int)$this->cfg('sliding_window', 0);
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, false);
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$flat ?: ($slots ? 'batch' : 1)]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, [$flat ?: 'batch']) : null;
        $startsIn = $flat ? new Input('starts', DType::Int64, [$flat + 1]) : null;
        if ($embedInGraph) {   // (the flat token batch: tokens [1, N], one row of every sequence's tokens)
            $token = new Input('tokens', DType::Int64, $flat ? [1, 'tokens'] : ($slots ? ['batch', 'seq'] : ['seq']));
            if ($slots) {
                [$b, $t] = [$token->shape[0], $token->shape[1]];
                $x = $this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0));
            } else {
                $b = 1; $t = $token->shape[0];
                $x = new Reshape($this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0)), [1, $t, $hid]);
            }
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, 'seq', $hid]);
            [$b, $t] = [$x->shape[0], $x->shape[1]];
        }
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;
            $state[$name] = new Input($name, $dt, $shape);
        }
        $positions = $flat ? new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t])   // (each token's own position)
            : ($slots ? new Reshape(new Reshape($position, [$b, 1]) + new Arange(0, $t), [$b, 1, $t]) : new Reshape($position, [1]) + new Arange(0, $t));
        $ropeFreqs = $this->weights->has($this->prefix . 'rope_freqs.weight') ? $this->weights->get($this->prefix . 'rope_freqs.weight') : null;
        $out = [];
        for ($l = 0; $l < $nl; $l++) {
            $p = "layers.$l.";
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            if ($this->isAttention($l)) {
                $hk = (int)$this->cfg('layer_kv_heads')[$l];
                $sliding = (bool)$this->cfg('layer_sliding')[$l];
                $theta = $sliding ? (float)$this->cfg('rope_local_base_freq', 10000.0) : (float)$this->cfg('rope_theta', 1e6);
                $scaling = !$sliding && $ropeFreqs !== null ? ['freq_factors' => $ropeFreqs] : [];
                $rope = fn($e, int $heads) => new Reshape(new Permute(new Rope(new Permute($e, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $heads * $d]);
                $q = $rope(new RmsNorm(new Reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]), $this->w($p . 'self_attn.q_norm.weight'), $eps, false), $h);
                $k = $rope(new RmsNorm(new Reshape($this->linear($n, $p . 'self_attn.k_proj'), [$b, $t, $hk, $d]), $this->w($p . 'self_attn.k_norm.weight'), $eps, false), $hk);
                $v = $this->linear($n, $p . 'self_attn.v_proj');
                $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk, null, $sliding ? $window : 0, $this->cacheLayout, $slotsIn, starts: $startsIn);
                [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
                $gate = new Sigmoid($this->linear($n, $p . 'self_attn.gate'));   // [B, T, heads]
                $a = new Reshape(new Reshape($a, [$b, $t, $h, $d]) * new Reshape($gate, [$b, $t, $h, 1]), [$b, $t, $h * $d]);
                $mix = $this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj');
            } else {
                $bcx = $this->linear($n, $p . 'shortconv.in_proj');   // [B, T, 3 * hidden]: b, c, x
                $bb = new Slice($bcx, [[null, null], [null, null], [0, $hid]]);
                $cc = new Slice($bcx, [[null, null], [null, null], [$hid, 2 * $hid]]);
                $xx = new Slice($bcx, [[null, null], [null, null], [2 * $hid, 3 * $hid]]);
                $s = $state["conv.$l"];
                if ($slots) {   // the slots' rows of the pool; a row at position 0 starts from nothing
                    $fresh = new Reshape(new Equal($position, 0), [$flat ?: $b, 1, 1]);
                    $s = new Where($fresh, 0.0, new Take($s, $slotsIn, 0));
                }
                $conv = new CausalConv1d($bb * $xx, $s, $this->w($p . 'shortconv.conv.weight'), false, $startsIn);   // [B, T, hidden] (flat: each sequence's tokens from its own state)
                $out["out.conv.$l"] = $slots ? new SetRows($state["conv.$l"], $slotsIn, $conv->state) : $conv->state;
                $mix = $this->linear($this->label($cc * $conv, $l, 'conv'), $p . 'shortconv.out_proj');
            }
            $x = $x + $this->label($norm($mix, $p . 'post_attention_layernorm.weight'), $l, 'attn');
            $n = $this->label($norm($x, $p . 'pre_feedforward_layernorm.weight'), $l, 'mlp_norm');
            $m = $this->linear(new Silu($this->linear($n, $p . 'mlp.gate_proj')) * $this->linear($n, $p . 'mlp.up_proj'), $p . 'mlp.down_proj');
            $x = $x + $this->label($norm($m, $p . 'post_feedforward_layernorm.weight'), $l, 'mlp');
            $x = $this->label($x, $l, 'out');
        }
        if ($flat) {   // each sequence's last token: [R, hidden]
            $x = new Take(new Reshape($x, [$t, $hid]), new Input('last', DType::Int64, [$flat]), 0);
            $t = $flat;
        } else {
            $x = new Take($x, new Reshape($t - 1, [1]), 1);
            $t = $b;
        }
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = \Skein\tap(new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32), 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
