<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, AttentionKv, Cast, Gelu, Graph, Input, MatMul, Permute, Reshape, RmsNorm, Rope, Take, Tanh, Topk};

/**
 * Gemma 3 (text): the embeddings scaled by sqrt(hidden), RMSNorm before and after both the attention and the MLP (four norms a layer), a
 * per-head RMSNorm of the queries and keys, a GELU (tanh) gated MLP, local layers (rotary base 10,000, a sliding window) and every
 * `sliding_window_pattern`-th layer global (the configured rotary base), the embedding as the output projection. Weights under the Hugging
 * Face names (model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm,
 * pre_feedforward_layernorm, mlp.{gate,up,down}_proj, post_feedforward_layernorm}). Gemma's norms scale by (1 + w); a GGUF file holds w + 1
 * already (config norm_offset false).
 * Gemma 1 (`gemma`, the same class): Gemma 2's layers with one norm before each of the attention and the MLP, no sliding windows, no soft-capping.
 * Gemma 2 (`gemma2`, the same class): no query/key norms, the sliding window on every other layer (the even ones; 4096), the scores soft-capped
 * (attn_logit_softcapping, attention's `softcap`) and the final logits (final_logit_softcapping).
 * A local layer's token at p sees the keys p - `sliding_window` + 1 .. p (attention_kv's window; 512 for Gemma 3), a global one all.
 */
class Gemma3 extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    private function cfg(string $k, mixed $d = null): mixed { return $this->config[$k] ?? $d; }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        $hk = (int)$this->cfg('num_key_value_heads');
        $d = (int)$this->cfg('head_dim');
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
            $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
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

    /** T symbolic: the logits of the last token. $slots > 0: the batch form over slot pools (CausalLM::decoder()); $flat > 0: the flat token
     * batch of $flat sequences over pools of $slots rows */
    private function build(int $maxLen, bool $embedInGraph, int $sampleK = 0, int $slots = 0, int $flat = 0): Graph
    {
        $window = (int)$this->cfg('sliding_window', 0);
        $eps = (float)$this->cfg('rms_norm_eps', 1e-6);
        $off = (bool)$this->cfg('norm_offset', true);
        $h = (int)$this->cfg('num_attention_heads');
        $hk = (int)$this->cfg('num_key_value_heads');
        $d = (int)$this->cfg('head_dim');
        $hid = $this->hiddenSize();
        $pattern = (int)$this->cfg('sliding_window_pattern', 6);
        $g1 = $this->cfg('model_type') === 'gemma';   // (archs round 14) Gemma 1: one norm before the attention and one before the MLP, nothing after
        $qkNorm = !$g1 && $this->cfg('model_type') !== 'gemma2';
        $attnCap = (float)$this->cfg('attn_logit_softcapping', 0.0);
        $finalCap = (float)$this->cfg('final_logit_softcapping', 0.0);
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, $off);   // in Float32, scaled, then the model's dtype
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
        $x = $x * new Cast(\Buffers\Buffer::fromString(pack('g', sqrt($hid)), false)->view(DType::Float32, []), $this->dtype);   // the embedding scale, in the model's dtype (as transformers)
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;   // a pool: one row per slot
            $state[$name] = new Input($name, $dt, $shape);
        }
        $positions = $flat ? new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t])   // each token's own position, [1, 1, N]
            : ($slots ? new Reshape(new Reshape($position, [$b, 1]) + new Arange(0, $t), [$b, 1, $t])   // per row, [B, 1, T]
            : new Reshape($position, [1]) + new Arange(0, $t));   // [T]
        $thetas = ['global' => (float)$this->cfg('rope_theta', 1e6), 'local' => (float)$this->cfg('rope_local_base_freq', 10000.0)];
        $globalFactors = rope_freq_factors($d, $thetas['global'], $this->cfg('rope_scaling'));
        $out = [];
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            $p = "layers.$l.";
            $global = $g1 || ($l + 1) % $pattern === 0;
            $theta = $thetas[$global ? 'global' : 'local'];
            $scaling = $global && $globalFactors ? ['freq_factors' => $globalFactors] : [];   // (round 100) the global layers' rope_scaling (Gemma 3 4B and up: linear 8); the local ones none
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            $q = new Reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]);
            $k = new Reshape($this->linear($n, $p . 'self_attn.k_proj'), [$b, $t, $hk, $d]);
            if ($qkNorm) {   // (Gemma 2 has none)
                $q = new RmsNorm($q, $this->w($p . 'self_attn.q_norm.weight'), $eps, $off);
                $k = new RmsNorm($k, $this->w($p . 'self_attn.k_norm.weight'), $eps, $off);
            }
            $v = $this->linear($n, $p . 'self_attn.v_proj');
            $q = new Reshape(new Permute(new Rope(new Permute($q, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $h * $d]);
            $k = new Reshape(new Permute(new Rope(new Permute($k, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $hk * $d]);
            $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk,
                (float)$this->cfg('query_pre_attn_scalar', $d) ** -0.5, $global ? 0 : $window, $this->cacheLayout, $slotsIn, softcap: $attnCap, starts: $startsIn);
            [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
            $o = $this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj');
            $x = $x + $this->label($g1 ? $o : $norm($o, $p . 'post_attention_layernorm.weight'), $l, 'attn');
            $n = $this->label($norm($x, $p . ($g1 ? 'post_attention_layernorm.weight' : 'pre_feedforward_layernorm.weight')), $l, 'mlp_norm');
            $m = $this->linear(new Gelu($this->linear($n, $p . 'mlp.gate_proj'), true) * $this->linear($n, $p . 'mlp.up_proj'), $p . 'mlp.down_proj');
            $x = $this->label($x + $this->label($g1 ? $m : $norm($m, $p . 'post_feedforward_layernorm.weight'), $l, 'mlp'), $l, 'out');
        }
        if ($flat) {   // each sequence's last token: [R, hidden]
            $x = new Take(new Reshape($x, [$t, $hid]), new Input('last', DType::Int64, [$flat]), 0);
            $t = $flat;
        } else {
            $x = new Take($x, new Reshape($t - 1, [1]), 1);   // the last token (of each row)
            $t = $b;
        }
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32);
        if ($finalCap != 0.0) $logits = new Tanh($logits / $finalCap) * $finalCap;   // (Gemma 2) the final logits soft-capped
        $logits = \Skein\tap($logits, 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
