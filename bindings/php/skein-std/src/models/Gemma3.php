<?php
namespace Skein\models;

use Buffers\DType;
use Skein\{Graph, Input};
use function Skein\{rope, argmax, attention_kv, cast, gelu, iota, permute_dims, reshape, rms_norm, take, topk};

/**
 * Gemma 3 (text): the embeddings scaled by sqrt(hidden), RMSNorm before and after both the attention and the MLP (four norms a layer), a
 * per-head RMSNorm of the queries and keys, a GELU (tanh) gated MLP, local layers (rotary base 10,000, a sliding window) and every
 * `sliding_window_pattern`-th layer global (the configured rotary base), the embedding as the output projection. Weights under the Hugging
 * Face names (model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm,
 * pre_feedforward_layernorm, mlp.{gate,up,down}_proj, post_feedforward_layernorm}). Gemma's norms scale by (1 + w); a GGUF file holds w + 1
 * already (config norm_offset false).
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

    /** T symbolic: the logits of the last token. $slots > 0: the batch form over slot pools (CausalLM::decoder()) */
    private function build(int $maxLen, bool $embedInGraph, int $sampleK = 0, int $slots = 0): Graph
    {
        $window = (int)$this->cfg('sliding_window', 0);
        $eps = (float)$this->cfg('rms_norm_eps', 1e-6);
        $off = (bool)$this->cfg('norm_offset', true);
        $h = (int)$this->cfg('num_attention_heads');
        $hk = (int)$this->cfg('num_key_value_heads');
        $d = (int)$this->cfg('head_dim');
        $hid = $this->hiddenSize();
        $pattern = (int)$this->cfg('sliding_window_pattern', 6);
        $norm = fn($x, string $w) => rms_norm($x, $this->w($w), $eps, $off);   // in Float32, scaled, then the model's dtype
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$slots ? 'batch' : 1]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, ['batch']) : null;
        $b = 1;
        if ($embedInGraph && $slots) {
            $token = new Input('tokens', DType::Int64, ['batch', 'seq']);
            [$b, $t] = [$token->shape[0], $token->shape[1]];
            $x = take($this->weights->converted($this->embeddingName(), $this->dtype), $token, 0);   // [B, T, hidden]
        } elseif ($embedInGraph) {
            $token = new Input('tokens', DType::Int64, ['seq']);
            $t = $token->shape[0];
            $x = reshape(take($this->weights->converted($this->embeddingName(), $this->dtype), $token, 0), [1, $t, $hid]);
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, 'seq', $hid]);
            if ($slots) $b = $x->shape[0];
            $t = $x->shape[1];
        }
        $x = $x * cast(\Buffers\Buffer::fromString(pack('g', sqrt($hid)), false)->view(DType::Float32, []), $this->dtype);   // the embedding scale, in the model's dtype (as transformers)
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;   // a pool: one row per slot
            $state[$name] = new Input($name, $dt, $shape);
        }
        $positions = $slots ? reshape(reshape($position, [$b, 1]) + \Skein\arange(0, $t), [$b, 1, $t])   // per row, [B, 1, T]
            : reshape($position, [1]) + \Skein\arange(0, $t);   // [T]
        $thetas = ['global' => (float)$this->cfg('rope_theta', 1e6), 'local' => (float)$this->cfg('rope_local_base_freq', 10000.0)];
        $out = [];
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            $p = "layers.$l.";
            $global = ($l + 1) % $pattern === 0;
            $theta = $thetas[$global ? 'global' : 'local'];
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            $q = rms_norm(reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]), $this->w($p . 'self_attn.q_norm.weight'), $eps, $off);
            $k = rms_norm(reshape($this->linear($n, $p . 'self_attn.k_proj'), [$b, $t, $hk, $d]), $this->w($p . 'self_attn.k_norm.weight'), $eps, $off);
            $v = $this->linear($n, $p . 'self_attn.v_proj');
            $q = reshape(permute_dims(rope(permute_dims($q, [0, 2, 1, 3]), $positions, $theta), [0, 2, 1, 3]), [$b, $t, $h * $d]);
            $k = reshape(permute_dims(rope(permute_dims($k, [0, 2, 1, 3]), $positions, $theta), [0, 2, 1, 3]), [$b, $t, $hk * $d]);
            [$a, $out["out.k.$l"], $out["out.v.$l"]] = attention_kv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk,
                (float)$this->cfg('query_pre_attn_scalar', $d) ** -0.5, $global ? 0 : $window, $this->cacheLayout, $slotsIn);
            $x = $x + $this->label($norm($this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj'), $p . 'post_attention_layernorm.weight'), $l, 'attn');
            $n = $this->label($norm($x, $p . 'pre_feedforward_layernorm.weight'), $l, 'mlp_norm');
            $m = $this->linear(gelu($this->linear($n, $p . 'mlp.gate_proj'), true) * $this->linear($n, $p . 'mlp.up_proj'), $p . 'mlp.down_proj');
            $x = $this->label($x + $this->label($norm($m, $p . 'post_feedforward_layernorm.weight'), $l, 'mlp'), $l, 'out');
        }
        $x = take($x, reshape($t - 1, [1]), 1);   // the last token (of each row)
        $t = $b;
        $x = \Skein\tap($norm($x, 'norm.weight'), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->weights->converted($headName, $this->dtype);
        $logits = \Skein\tap(cast(reshape(\Skein\matmul($this->act($x, $headName), permute_dims($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32), 'logits');
        $extra = [];
        if ($sampleK > 0) [$extra['top.values'], $extra['top.indices']] = topk($logits, $sampleK, -1);
        return $this->describe(new Graph(['logits' => $logits, 'next' => argmax($logits, -1)] + $extra + $out));
    }
}
