<?php
namespace Skein\models;

use Buffers\{DType, Tensor};
use Skein\{Expression, Graph, Input};
use function Skein\{apply_rope, argmax, attention_kv, cast, concat, exp, gated_delta_rule_chunk, gated_delta_rule_step, iota, matmul, neg, permute_dims, reshape, repeat_interleave, rms_norm, rope_cos_sin, rope_inv_freq, sigmoid, silu, slice, softplus, sum, take, topk};

/**
 * Qwen3.5 (text): a hybrid of gated delta-rule linear attention layers (a short causal convolution and a recurrent matrix state per layer) and full attention layers (grouped query
 * attention with an output gate, QK norm and partial rotary embeddings), a SwiGLU MLP, and RMSNorm with the (1 + weight) convention. The vision tower and the multi-token-prediction head are ignored.
 *
 * Every layer type is plain operations with its state in and out of the graph: the key/value caches [1, Hk, MAX, D], the convolution state [1, conv_dim, K-1] and the delta-rule state
 * [1, Hv, Dk, Dv] (Float32). step() takes one token (the recurrent form); prefill() takes a chunk of tokens at once (the chunked form of the delta rule, a causal convolution as shifted
 * products, attention of the chunk against the cache).
 *
 * The multimodal rotary embedding has three position components (time, height, width); for text all three are the position of the token, which is the ordinary rotary embedding, so the
 * interleaved layout of mrope_section does not matter here.
 */
final class Qwen3_5 extends CausalLM
{
    public function __construct(\Skein\safetensors\Weights $weights, array $config, DType $dtype = DType::Float32, string $prefix = 'model.language_model.')
    {
        parent::__construct($weights, $config, $dtype, $prefix);
        if (!($config['attn_output_gate'] ?? true)) {
            throw new \RuntimeException('Qwen3.5 without the attention output gate (attn_output_gate: false) is not implemented');
        }
    }

    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    /** @return list<string> */
    public function layerTypes(): array
    {
        return $this->config['layer_types'];
    }

    private function dims(): array
    {
        $c = $this->config;
        return [
            'hk' => (int)$c['linear_num_key_heads'], 'hv' => (int)$c['linear_num_value_heads'], 'dk' => (int)$c['linear_key_head_dim'], 'dv' => (int)$c['linear_value_head_dim'],
            'ck' => (int)$c['linear_conv_kernel_dim'],
        ];
    }

    /** @return array{int, int, float} head dimension, rotary dimension, theta */
    private function rope(): array
    {
        $c = $this->config;
        $rp = $c['rope_parameters'] ?? [];
        $d = (int)($c['head_dim'] ?? intdiv($this->hiddenSize(), (int)$c['num_attention_heads']));
        $factor = (float)($rp['partial_rotary_factor'] ?? $c['partial_rotary_factor'] ?? 1.0);
        return [$d, (int)($d * $factor), (float)($rp['rope_theta'] ?? $c['rope_theta'] ?? 10000.0)];
    }

    public function stateSpec(int $maxLen): array
    {
        $c = $this->config;
        ['hv' => $hv, 'hk' => $hk, 'dk' => $dk, 'dv' => $dv, 'ck' => $ck] = $this->dims();
        [$d] = $this->rope();
        $spec = [];
        foreach ($this->layerTypes() as $l => $type) {
            if ($type === 'linear_attention') {
                $spec["conv.$l"] = [$this->dtype, [1, 2 * $hk * $dk + $hv * $dv, $ck - 1]];
                $spec["ssm.$l"] = [DType::Float32, [1, $hv, $dk, $dv]];
            } else {
                $spec["k.$l"] = [$this->dtype, [1, (int)$c['num_key_value_heads'], $maxLen, $d]];
                $spec["v.$l"] = [$this->dtype, [1, (int)$c['num_key_value_heads'], $maxLen, $d]];
            }
        }
        return $spec;
    }

    /** RMSNorm of Qwen3.5: statistics and the product with (1 + weight) in Float32, rounded once */
    private function norm(Expression|Tensor $x, string $name): Expression
    {
        return rms_norm($x, $this->weights->converted($this->prefix . $name, DType::Float32), (float)($this->config['rms_norm_eps'] ?? 1e-6), offset: true);
    }

    /** the gated delta rule layer for $t tokens ($x [1, T, hidden]). @return array{Expression, array<string, Expression>} the output and the new states */
    private function linearAttention(int $l, Expression|Tensor $x, array $state, int $t): array
    {
        ['hv' => $hv, 'hk' => $hk, 'dk' => $dk, 'dv' => $dv, 'ck' => $ck] = $this->dims();
        $p = "layers.$l.linear_attn.";
        $keyDim = $hk * $dk;
        $valueDim = $hv * $dv;
        $convDim = 2 * $keyDim + $valueDim;
        $f = DType::Float32;
        $eps = (float)($this->config['rms_norm_eps'] ?? 1e-6);
        $mixed = $this->linear($x, $p . 'in_proj_qkv');                                   // [1,T,convDim]
        $z = reshape($this->linear($x, $p . 'in_proj_z'), [1, $t, $hv, $dv]);
        $b = reshape($this->linear($x, $p . 'in_proj_b'), [1, $t, $hv]);
        $a = reshape($this->linear($x, $p . 'in_proj_a'), [1, $t, $hv]);
        // causal depthwise convolution over the last K tokens: the state holds K-1 of them; the output at t is sum_j window[t + j] * w[j]
        $window = concat([$state["conv.$l"], permute_dims($mixed, [0, 2, 1])], 2);        // [1,convDim,K-1+T]
        $w = reshape($this->w($p . 'conv1d.weight'), [1, $convDim, $ck]);
        $acc = null;
        for ($j = 0; $j < $ck; $j++) {
            $term = slice($window, [[null, null], [null, null], [$j, $j + $t]]) * reshape(slice($w, [[null, null], [null, null], [$j, $j + 1]]), [1, $convDim, 1]);
            $acc = $acc === null ? $term : $acc + $term;
        }
        $conv = permute_dims(silu($acc), [0, 2, 1]);                                      // [1,T,convDim]
        $newConv = slice($window, [[null, null], [null, null], [$t, $t + $ck - 1]]);
        $q = reshape(slice($conv, [[null, null], [null, null], [0, $keyDim]]), [1, $t, $hk, $dk]);
        $k = reshape(slice($conv, [[null, null], [null, null], [$keyDim, 2 * $keyDim]]), [1, $t, $hk, $dk]);
        $v = reshape(slice($conv, [[null, null], [null, null], [2 * $keyDim, $convDim]]), [1, $t, $hv, $dv]);
        $rep = intdiv($hv, $hk);
        $q = repeat_interleave($q, $rep, 2);
        $k = repeat_interleave($k, $rep, 2);
        $beta = cast(sigmoid($b), $f);                                                     // [1,T,hv]
        $aLog = $this->weights->converted($this->prefix . $p . 'A_log', $f);
        $dtBias = $this->weights->converted($this->prefix . $p . 'dt_bias', $f);
        $g = neg(exp($aLog)) * softplus(cast($a, $f) + $dtBias);                           // [1,T,hv]
        if ($t === 1) {
            [$core, $s] = gated_delta_rule_step(reshape($q, [1, $hv, $dk]), reshape($k, [1, $hv, $dk]), reshape($v, [1, $hv, $dv]), reshape($g, [1, $hv]), reshape($beta, [1, $hv]), $state["ssm.$l"]);
            $core = reshape($core, [1, 1, $hv, $dv]);
        } else {
            [$core, $s] = gated_delta_rule_chunk($q, $k, $v, $g, $beta, $state["ssm.$l"]);
        }
        // gated RMSNorm: normalise over dv, scale by the weight (plain, not 1 + w), gate with silu(z)
        $core = rms_norm($core, $this->weights->converted($this->prefix . $p . 'norm.weight', $f), $eps) * silu(cast($z, $f));
        $core = cast(reshape($core, [1, $t, $valueDim]), $this->dtype);
        return [$this->linear($core, $p . 'out_proj'), ["conv.$l" => $newConv, "ssm.$l" => $s]];
    }

    /** the full attention layer for $t tokens. @return array{Expression, array<string, Expression>} */
    private function fullAttention(int $l, Expression|Tensor $x, array $state, $cos, $sin, $position, int $t): array
    {
        $c = $this->config;
        $p = "layers.$l.self_attn.";
        $h = (int)$c['num_attention_heads'];
        $hk = (int)$c['num_key_value_heads'];
        [$d, $rd] = $this->rope();
        $qg = reshape($this->linear($x, $p . 'q_proj'), [1, $t, $h, 2 * $d]);
        $q = slice($qg, [[null, null], [null, null], [null, null], [0, $d]]);
        $gate = reshape(slice($qg, [[null, null], [null, null], [null, null], [$d, null]]), [1, $t, $h * $d]);
        $q = permute_dims($this->norm($q, $p . 'q_norm.weight'), [0, 2, 1, 3]);
        $k = permute_dims($this->norm(reshape($this->linear($x, $p . 'k_proj'), [1, $t, $hk, $d]), $p . 'k_norm.weight'), [0, 2, 1, 3]);
        $v = $this->linear($x, $p . 'v_proj');
        $q = reshape(permute_dims(apply_rope($q, $cos, $sin, $rd), [0, 2, 1, 3]), [1, $t, $h * $d]);
        $k = reshape(permute_dims(apply_rope($k, $cos, $sin, $rd), [0, 2, 1, 3]), [1, $t, $hk * $d]);
        [$a, $kc, $vc] = attention_kv($q, $k, $v, $state["k.$l"], $state["v.$l"], $position, $h, $hk);
        $a = $a * sigmoid($gate);
        return [$this->linear($a, $p . 'o_proj'), ["k.$l" => $kc, "v.$l" => $vc]];
    }

    public function step(int $maxLen, bool $embedInGraph = true, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, 1, $embedInGraph, true, $sampleK);
    }

    /** the graph of $chunk tokens at once: inputs `tokens` (Int64 [chunk]) or `embeds`, `position` (the first position) and the states; outputs only the new states */
    public function prefill(int $maxLen, int $chunk, bool $embedInGraph = true): Graph
    {
        return $this->build($maxLen, $chunk, $embedInGraph, false);
    }

    private function build(int $maxLen, int $t, bool $embedInGraph, bool $head, int $sampleK = 0): Graph
    {
        $position = new Input('position', DType::Int64, [1]);
        if ($embedInGraph) {
            $token = new Input($t === 1 ? 'token' : 'tokens', DType::Int64, [$t]);
            $x = reshape(take($this->weights->converted($this->embeddingName(), $this->dtype), $token, 0), [1, $t, $this->hiddenSize()]);
        } else {
            $x = new Input('embeds', $this->dtype, [1, $t, $this->hiddenSize()]);
        }
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            $state[$name] = new Input($name, $dt, $shape);
        }
        [$d, $rd, $theta] = $this->rope();
        $positions = reshape($position, [1]) + iota(1, 0, $t);                              // [T]
        [$cos, $sin] = rope_cos_sin(reshape($positions, [1, 1, $t]), rope_inv_freq($rd, $theta));   // [1,1,T,rd]
        $out = [];
        foreach ($this->layerTypes() as $l => $type) {
            $r = $x;
            $n = $this->norm($x, "layers.$l.input_layernorm.weight");
            [$mix, $new] = $type === 'linear_attention' ? $this->linearAttention($l, $n, $state, $t) : $this->fullAttention($l, $n, $state, $cos, $sin, $position, $t);
            foreach ($new as $name => $e) {
                $out["out.$name"] = $e;
            }
            $x = $r + $mix;
            $r = $x;
            $n = $this->norm($x, "layers.$l.post_attention_layernorm.weight");
            $x = $r + $this->linear(silu($this->linear($n, "layers.$l.mlp.gate_proj")) * $this->linear($n, "layers.$l.mlp.up_proj"), "layers.$l.mlp.down_proj");
        }
        if (!$head) {
            return new Graph($out);
        }
        $x = $this->norm($x, 'norm.weight');
        $headW = $this->weights->converted($this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName(), $this->dtype);
        $logits = cast(reshape(matmul($x, permute_dims($headW, [1, 0])), [1, $this->vocabSize()]), DType::Float32);
        $extra = [];
        if ($sampleK > 0) {
            [$extra['top.values'], $extra['top.indices']] = topk($logits, $sampleK, -1);
        }
        return new Graph(['logits' => $logits, 'next' => argmax($logits, -1)] + $extra + $out);
    }
}
