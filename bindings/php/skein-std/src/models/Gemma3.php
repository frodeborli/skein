<?php
namespace Skein\models;

use Buffers\DType;
use Skein\{Graph, Input};
use function Skein\{rope, argmax, attention_kv, cast, gelu, iota, permute_dims, reshape, rms_norm, rope_cos_sin, rope_inv_freq, take, topk};

/**
 * Gemma 3 (text): the embeddings scaled by sqrt(hidden), RMSNorm before and after both the attention and the MLP (four norms a layer), a
 * per-head RMSNorm of the queries and keys, a GELU (tanh) gated MLP, local layers (rotary base 10,000, a sliding window) and every
 * `sliding_window_pattern`-th layer global (the configured rotary base), the embedding as the output projection. Weights under the Hugging
 * Face names (model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, self_attn.{q,k}_norm, post_attention_layernorm,
 * pre_feedforward_layernorm, mlp.{gate,up,down}_proj, post_feedforward_layernorm}). Gemma's norms scale by (1 + w); a GGUF file holds w + 1
 * already (config norm_offset false).
 *
 * The sliding window is not applied: up to `sliding_window` positions (512 for Gemma 3) a local layer sees what a global one sees, and the
 * contexts beyond that need the window in attention_kv (feature ledger).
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
            $spec["k.$l"] = [$this->dtype, [1, $hk, $maxLen, $d]];
            $spec["v.$l"] = [$this->dtype, [1, $hk, $maxLen, $d]];
        }
        return $spec;
    }

    public function step(int $maxLen, bool $embedInGraph = true, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, 1, $embedInGraph, true, $sampleK);
    }

    public function prefill(int $maxLen, int $chunk, bool $embedInGraph = true): ?Graph
    {
        return $this->build($maxLen, $chunk, $embedInGraph, false);
    }

    private function build(int $maxLen, int $t, bool $embedInGraph, bool $head, int $sampleK = 0): Graph
    {
        $window = (int)$this->cfg('sliding_window', 0);
        if ($window > 0 && $maxLen > $window) {
            throw new \LengthException("Gemma 3's local layers see the last $window positions only, and this builder does not apply that window yet: a context of at most $window, not $maxLen");
        }
        $eps = (float)$this->cfg('rms_norm_eps', 1e-6);
        $off = (bool)$this->cfg('norm_offset', true);
        $h = (int)$this->cfg('num_attention_heads');
        $hk = (int)$this->cfg('num_key_value_heads');
        $d = (int)$this->cfg('head_dim');
        $hid = $this->hiddenSize();
        $pattern = (int)$this->cfg('sliding_window_pattern', 6);
        $norm = fn($x, string $w) => rms_norm($x, $this->w($w), $eps, $off);   // in Float32, scaled, then the model's dtype
        $position = new Input('position', DType::Int64, [1]);
        if ($embedInGraph) {
            $token = new Input($t === 1 ? 'token' : 'tokens', DType::Int64, [$t]);
            $x = reshape(take($this->weights->converted($this->embeddingName(), $this->dtype), $token, 0), [1, $t, $hid]);
        } else {
            $x = new Input('embeds', $this->dtype, [1, $t, $hid]);
        }
        $x = $x * cast(\Buffers\Buffer::fromString(pack('g', sqrt($hid)), false)->view(DType::Float32, []), $this->dtype);   // the embedding scale, in the model's dtype (as transformers)
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) $state[$name] = new Input($name, $dt, $shape);
        $positions = reshape(reshape($position, [1]) + iota(1, 0, $t), [1, 1, $t]);
        $tables = [];
        foreach (['global' => (float)$this->cfg('rope_theta', 1e6), 'local' => (float)$this->cfg('rope_local_base_freq', 10000.0)] as $kind => $theta) {
            $tables[$kind] = rope_cos_sin($positions, rope_inv_freq($d, $theta));
        }
        $out = [];
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            $p = "layers.$l.";
            [$cos, $sin] = $tables[($l + 1) % $pattern === 0 ? 'global' : 'local'];
            $n = $norm($x, $p . 'input_layernorm.weight');
            $q = rms_norm(reshape($this->linear($n, $p . 'self_attn.q_proj'), [1, $t, $h, $d]), $this->w($p . 'self_attn.q_norm.weight'), $eps, $off);
            $k = rms_norm(reshape($this->linear($n, $p . 'self_attn.k_proj'), [1, $t, $hk, $d]), $this->w($p . 'self_attn.k_norm.weight'), $eps, $off);
            $v = $this->linear($n, $p . 'self_attn.v_proj');
            $q = reshape(permute_dims(rope(permute_dims($q, [0, 2, 1, 3]), $cos, $sin), [0, 2, 1, 3]), [1, $t, $h * $d]);
            $k = reshape(permute_dims(rope(permute_dims($k, [0, 2, 1, 3]), $cos, $sin), [0, 2, 1, 3]), [1, $t, $hk * $d]);
            [$a, $out["out.k.$l"], $out["out.v.$l"]] = attention_kv($q, $k, $v, $state["k.$l"], $state["v.$l"], $position, $h, $hk,
                (float)$this->cfg('query_pre_attn_scalar', $d) ** -0.5);
            $x = $x + $norm($this->linear($a, $p . 'self_attn.o_proj'), $p . 'post_attention_layernorm.weight');
            $n = $norm($x, $p . 'pre_feedforward_layernorm.weight');
            $m = $this->linear(gelu($this->linear($n, $p . 'mlp.gate_proj'), true) * $this->linear($n, $p . 'mlp.up_proj'), $p . 'mlp.down_proj');
            $x = $x + $norm($m, $p . 'post_feedforward_layernorm.weight');
        }
        if (!$head) return new Graph($out);
        $x = $norm($x, 'norm.weight');
        $headW = $this->weights->converted($this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName(), $this->dtype);
        $logits = cast(reshape(\Skein\matmul($x, permute_dims($headW, [1, 0])), [1, $this->vocabSize()]), DType::Float32);
        $extra = [];
        if ($sampleK > 0) [$extra['top.values'], $extra['top.indices']] = topk($logits, $sampleK, -1);
        return new Graph(['logits' => $logits, 'next' => argmax($logits, -1)] + $extra + $out);
    }
}
