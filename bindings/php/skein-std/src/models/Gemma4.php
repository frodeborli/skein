<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, AttentionKv, Cast, Gelu, Graph, Input, MatMul, Permute, Reshape, RmsNorm, Rope, Slice, Take, Tanh, Topk};

/**
 * Gemma 4 (text, the dense models: e2b, e4b): Gemma 3's layers (four RMSNorms, per-head query and key norms, GELU gated MLP, embeddings scaled by
 * sqrt(hidden)) with
 *  - per-layer head dimensions: sliding layers (`layer_sliding`) head_dim_swa (256) at rotary base rope_local_base_freq, the others head_dim (512) at rope_theta with
 *    the file's `rope_freqs` as the frequencies' divisors; attention scale 1 (no pre-attention scaling), the sliding window on the sliding layers;
 *  - the values are the keys' projection when a layer has no v_proj, and always RMS-normalised without a weight (before the rotation: values are not rotated);
 *  - per-layer feed-forward widths (`layer_ff`);
 *  - the last `num_kv_shared_layers` layers have no keys and values of their own: layer il reads the cache of the last non-shared layer of its kind (sliding:
 *    n - 2, global: n - 1 for n the number of layers with their own); their attention is AttentionKv over that layer's state with its keys and values (the same values
 *    written again);
 *  - per-layer embeddings (hidden_size_per_layer_input, 256): a table [vocab, layers * 256] of the token and a projection of the embedding, normalised and summed, give
 *    each layer a vector it gates with its output (GELU(inp_gate x) * vector -> projection -> norm -> added);
 *  - each layer's output times a learned scalar (`layer_scalar`), the final logits soft-capped (final_logit_softcapping).
 * The norms hold w + 1 already in a GGUF file (config norm_offset false).
 */
class Gemma4 extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    private function cfg(string $k, mixed $d = null): mixed { return $this->config[$k] ?? $d; }

    private function headDim(int $l): int
    {
        return $this->cfg('layer_sliding')[$l] ? (int)$this->cfg('head_dim_swa') : (int)$this->cfg('head_dim');
    }

    /** the layer whose cache layer $l reads (itself where it has its own) */
    private function kvSource(int $l): int
    {
        $n = (int)$this->cfg('num_hidden_layers') - (int)$this->cfg('num_kv_shared_layers', 0);
        if ($l < $n) return $l;
        return $n - ($this->cfg('layer_sliding')[$l] ? 2 : 1);
    }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        $maxLen = intdiv($maxLen + 255, 256) * 256;   // (ggml-cuda's flash attention for a head dimension of 512 wants key lengths in multiples of 256: the caches are that long, the mask hides the rest)
        $hk = (int)$this->cfg('num_key_value_heads');
        for ($l = 0; $l < (int)$this->cfg('num_hidden_layers'); $l++) {
            if ($this->kvSource($l) !== $l) continue;
            $d = $this->headDim($l);
            $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
            $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape($hk, $maxLen, $d)];
        }
        return $spec;
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        if (!$embedInGraph) throw new \LogicException('Gemma 4 needs the token ids inside the graph (its per-layer embeddings are looked up by token)');
        return $this->build($maxLen, $sampleK, $slots);
    }

    /** (compiler 4, item 1+4) the flat token batch: Llama::flatDecoder()'s inputs and results */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, $sampleK, $pool, $rows);
    }

    /** $slots > 0: the batch form over slot pools; $flat > 0: the flat token batch of $flat sequences over pools of $slots rows */
    private function build(int $maxLen, int $sampleK, int $slots, int $flat = 0): Graph
    {
        $eps = (float)$this->cfg('rms_norm_eps', 1e-6);
        $off = (bool)$this->cfg('norm_offset', false);
        $h = (int)$this->cfg('num_attention_heads');
        $hk = (int)$this->cfg('num_key_value_heads');
        $hid = $this->hiddenSize();
        $nl = (int)$this->cfg('num_hidden_layers');
        $pl = (int)$this->cfg('hidden_size_per_layer_input');
        $window = (int)$this->cfg('sliding_window', 0);
        $norm = fn($x, string $w) => new RmsNorm($x, $this->w($w), $eps, $off);
        $position = new Input($slots ? 'positions' : 'position', DType::Int64, [$flat ?: ($slots ? 'batch' : 1)]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, [$flat ?: 'batch']) : null;
        $startsIn = $flat ? new Input('starts', DType::Int64, [$flat + 1]) : null;
        if ($slots) {   // (the flat token batch: tokens [1, N], one row of every sequence's tokens)
            $token = $flat ? new Input('tokens', DType::Int64, [1, 'tokens']) : new Input('tokens', DType::Int64, ['batch', 'seq']);
            [$b, $t] = [$token->shape[0], $token->shape[1]];
            $x = $this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0));
            $tl = $this->widen(new Take($this->weights->converted($this->prefix . 'embed_tokens_per_layer.weight', $this->weightDtype), $token, 0));
        } else {
            $token = new Input('tokens', DType::Int64, ['seq']);
            $b = 1; $t = $token->shape[0];
            $x = new Reshape($this->widen(new Take($this->weights->converted($this->embeddingName(), $this->weightDtype), $token, 0)), [1, $t, $hid]);
            $tl = new Reshape($this->widen(new Take($this->weights->converted($this->prefix . 'embed_tokens_per_layer.weight', $this->weightDtype), $token, 0)), [1, $t, $nl * $pl]);
        }
        $x = $x * new Cast(\Buffers\Buffer::fromString(pack('g', sqrt($hid)), false)->view(DType::Float32, []), $this->dtype);
        // the per-layer inputs [B, T, layers, pl]: (norm(projection(x) / sqrt(hidden)) + token's table row * sqrt(pl)) / sqrt(2)
        $proj = new Reshape($this->linear($x, 'per_layer_model_projection') * (1.0 / sqrt($hid)), [$b, $t, $nl, $pl]);
        $proj = $norm($proj, 'per_layer_projection_norm.weight');
        $perLayer = ($proj + new Reshape($tl * sqrt($pl), [$b, $t, $nl, $pl])) * (1.0 / sqrt(2.0));
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;
            $state[$name] = new Input($name, $dt, $shape);
        }
        $positions = $flat ? new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t])   // (each token's own position)
            : ($slots ? new Reshape(new Reshape($position, [$b, 1]) + new Arange(0, $t), [$b, 1, $t]) : new Reshape($position, [1]) + new Arange(0, $t));
        $ropeFreqs = $this->weights->has($this->prefix . 'rope_freqs.weight') ? $this->weights->get($this->prefix . 'rope_freqs.weight') : null;
        $out = [];
        $kv = [];   // the keys and values (rotated, normalised) of each layer with its own, for the layers that share them
        for ($l = 0; $l < $nl; $l++) {
            $p = "layers.$l.";
            $sliding = (bool)$this->cfg('layer_sliding')[$l];
            $d = $this->headDim($l);
            $theta = $sliding ? (float)$this->cfg('rope_local_base_freq', 10000.0) : (float)$this->cfg('rope_theta', 1e6);
            $scaling = !$sliding && $ropeFreqs !== null ? ['freq_factors' => $ropeFreqs] : [];
            $src = $this->kvSource($l);
            $n = $this->label($norm($x, $p . 'input_layernorm.weight'), $l, 'attn_norm');
            $q = new RmsNorm(new Reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]), $this->w($p . 'self_attn.q_norm.weight'), $eps, $off);
            $q = new Reshape(new Permute(new Rope(new Permute($q, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $h * $d]);
            if ($src === $l) {
                $kp = $this->linear($n, $p . 'self_attn.k_proj');
                $vp = $this->weights->has($this->real($this->prefix . $p . 'self_attn.v_proj.weight')) ? $this->linear($n, $p . 'self_attn.v_proj') : $kp;
                $k = new RmsNorm(new Reshape($kp, [$b, $t, $hk, $d]), $this->w($p . 'self_attn.k_norm.weight'), $eps, $off);
                $k = new Reshape(new Permute(new Rope(new Permute($k, [0, 2, 1, 3]), $positions, $theta, 0, false, $scaling), [0, 2, 1, 3]), [$b, $t, $hk * $d]);
                $v = new Reshape(new RmsNorm(new Reshape($vp, [$b, $t, $hk, $d]), null, $eps), [$b, $t, $hk * $d]);
                $kv[$l] = [$k, $v];
            } else {
                [$k, $v] = $kv[$src];
            }
            $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$src"], $state["v.$src"], $position, $h, $hk, 1.0, $sliding ? $window : 0, $this->cacheLayout, $slotsIn, starts: $startsIn);
            if ($src === $l) [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
            $x = $x + $this->label($norm($this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj'), $p . 'post_attention_layernorm.weight'), $l, 'attn');
            $n = $this->label($norm($x, $p . 'pre_feedforward_layernorm.weight'), $l, 'mlp_norm');
            $m = $this->linear(new Gelu($this->linear($n, $p . 'mlp.gate_proj'), true) * $this->linear($n, $p . 'mlp.up_proj'), $p . 'mlp.down_proj');
            $x = $x + $this->label($norm($m, $p . 'post_feedforward_layernorm.weight'), $l, 'mlp');
            if ($pl > 0) {   // the per-layer embedding
                $g = new Gelu($this->linear($x, $p . 'per_layer_input_gate'), true);
                $vec = new Reshape(new Slice($perLayer, [[null, null], [null, null], [$l, $l + 1], [null, null]]), [$b, $t, $pl]);
                $x = $x + $norm($this->linear($g * $vec, $p . 'per_layer_projection'), $p . 'per_layer_post_norm.weight');
            }
            if ($this->weights->has($this->real($this->prefix . $p . 'layer_scalar.weight'))) $x = $x * $this->w($p . 'layer_scalar.weight');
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
        $logits = new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32);
        if (($cap = (float)$this->cfg('final_logit_softcapping', 0.0)) != 0.0) $logits = new Tanh($logits / $cap) * $cap;
        $logits = \Skein\tap($logits, 'logits');
        $extra = [];
        if ($sampleK > 0) $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
