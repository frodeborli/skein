<?php
namespace Skein\models;

use Buffers\{DType, Tensor};
use Skein\{Expression, Graph, Input};
use function Skein\{add_rms_norm, apply_rope, argmax, attention_kv, cast, causal_conv1d_update, concat, equal, exp, gated_delta_rule_chunk, gated_delta_rule_decode, gated_delta_rule_step, iota, less, matmul, maximum, neg, permute_dims, reshape, repeat_interleave, rms_norm, rope_cos_sin, rope_inv_freq, sigmoid, silu, slice, softplus, sum, take, topk, where};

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

    /** rms_norm($x + $residual) with the model's norm $name, and the sum: one kernel where the backend has it */
    private function addNorm(Expression|Tensor $x, Expression|Tensor $residual, string $name): array
    {
        return add_rms_norm($x, $residual, $this->weights->converted($this->prefix . $name, DType::Float32), (float)($this->config['rms_norm_eps'] ?? 1e-6), offset: true);
    }

    /** the gated delta rule layer for $t tokens ($x [1, T, hidden]). @return array{Expression, array<string, Expression>} the output and the new states */
    private function linearAttention(int $l, Expression|Tensor $x, array $state, int $t, ?array &$defer = null): array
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
        if ($t === 1 && $defer === null) {   // one decode step: the convolution, the gates, the recurrence and the gated norm as two composites (two kernels on onnxruntime)
            [$conv, $newConv] = causal_conv1d_update(reshape($mixed, [1, $convDim]), $state["conv.$l"], reshape($this->w($p . 'conv1d.weight'), [$convDim, $ck]));
            $q = reshape(slice($conv, [[null, null], [0, $keyDim]]), [1, $hk, $dk]);
            $k = reshape(slice($conv, [[null, null], [$keyDim, 2 * $keyDim]]), [1, $hk, $dk]);
            $v = reshape(slice($conv, [[null, null], [2 * $keyDim, $convDim]]), [1, $hv, $dv]);
            [$y, $s] = gated_delta_rule_decode($q, $k, $v, $a, $b, $state["ssm.$l"], $this->weights->converted($this->prefix . $p . 'norm.weight', $f), reshape($z, [1, $hv, $dv]), $eps,
                rawGates: ['a' => reshape($a, [1, $hv]), 'b' => reshape($b, [1, $hv]), 'A_log' => $this->weights->converted($this->prefix . $p . 'A_log', $f), 'dt_bias' => $this->weights->converted($this->prefix . $p . 'dt_bias', $f)]);
            return [$this->linear(reshape($y, [1, 1, $valueDim]), $p . 'out_proj'), ["conv.$l" => $newConv, "ssm.$l" => $s]];
        }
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
        $beta = cast(sigmoid($b), $f);                                                     // [1,T,hv]
        $aLog = $this->weights->converted($this->prefix . $p . 'A_log', $f);
        $dtBias = $this->weights->converted($this->prefix . $p . 'dt_bias', $f);
        $g = neg(exp($aLog)) * softplus(cast($a, $f) + $dtBias);                           // [1,T,hv]
        $q = repeat_interleave($q, $rep, 2);
        $k = repeat_interleave($k, $rep, 2);
        if ($defer !== null) {   // speculative: the state after the accepted tokens is made once their number is known (see speculative())
            $defer = ['q' => $q, 'k' => $k, 'v' => $v, 'g' => $g, 'beta' => $beta, 'window' => $window];
        }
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
    private function fullAttention(int $l, Expression|Tensor $x, array $state, $cos, $sin, $position, int $t, ?string $p = null, ?string $cacheKey = null): array
    {
        $c = $this->config;
        $p ??= "layers.$l.self_attn.";
        $ck = $cacheKey ?? (string)$l;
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
        [$a, $kc, $vc] = attention_kv($q, $k, $v, $state["k.$ck"], $state["v.$ck"], $position, $h, $hk);
        $a = $a * sigmoid($gate);
        return [$this->linear($a, $p . 'o_proj'), ["k.$ck" => $kc, "v.$ck" => $vc]];
    }

    /** whether the checkpoint has the multi-token-prediction head (mtp.*): speculative() drafts with it */
    public function hasMtp(): bool
    {
        return $this->weights->has('mtp.fc.weight') && ($this->config['mtp_num_hidden_layers'] ?? 0) >= 1;
    }

    /** the states of speculative(): those of step() and the key/value caches of the MTP layer (k.mtp, v.mtp) */
    public function speculativeStateSpec(int $maxLen): array
    {
        $c = $this->config;
        [$d] = $this->rope();
        $kv = [$this->dtype, [1, (int)$c['num_key_value_heads'], $maxLen, $d]];
        return $this->stateSpec($maxLen) + ['k.mtp' => $kv, 'v.mtp' => $kv];
    }

    /**
     * One round of speculative decoding with the model's own multi-token-prediction head, as one graph (fixed shapes: CUDA graphs replay it).
     *
     * Inputs: `tokens` Int64 [k+1] (the last token, not yet in the states, then k drafts), `position` Int64 [1] (the position of the first), `fixed` Int64 [1] (-1: accept the
     * longest prefix of drafts that the model agrees with; n >= 0: take the first n + 1 tokens as they are, which feeds a prompt k + 1 tokens at a time), and the states of
     * speculativeStateSpec(). The model runs over the k + 1 tokens at once (prediction p_i after token i); m drafts are accepted (d_1..d_m equal p_0..p_{m-1}), so p_0..p_m
     * are the new tokens of the round. Outputs: `p` Int64 [k+1], `m` Int64 [1], `pm` (both: one read for the caller), `next.tokens` Int64 [k+1] ([p_m, the k new drafts]: the tokens of the next round),
     * `next.position` Int64 [1] (position + m + 1), and the new states.
     *
     * The states are those after the first m + 1 tokens: the key/value caches only by their length (a later round writes over what followed), the recurrent and convolution
     * states of the linear attention layers by the same chunk computed with the decay and the update of the tokens after the m + 1st set to none (a token with beta = 0 and
     * g = 0 leaves the state as it is), selected in the graph once m is known. The MTP layer then runs over the k + 1 rows (token i + 1 with the hidden state of token i, which
     * fills its cache for the accepted positions), drafts the first token from row m and the others one at a time from its own hidden state, as vLLM's MTP does.
     */
    public function speculative(int $maxLen, int $k): Graph
    {
        if (!$this->hasMtp()) {
            throw new \RuntimeException('This checkpoint has no multi-token-prediction head (mtp.*)');
        }
        $t = $k + 1;
        $hid = $this->hiddenSize();
        $tokens = new Input('tokens', DType::Int64, [$t]);
        $position = new Input('position', DType::Int64, [1]);
        $fixed = new Input('fixed', DType::Int64, [1]);
        $state = [];
        foreach ($this->speculativeStateSpec($maxLen) as $name => [$dt, $shape]) {
            $state[$name] = new Input($name, $dt, $shape);
        }
        $embT = $this->weights->converted($this->embeddingName(), $this->dtype);
        $headW = permute_dims($this->weights->converted($this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName(), $this->dtype), [1, 0]);
        [$d, $rd, $theta] = $this->rope();
        $invFreq = rope_inv_freq($rd, $theta);
        $rope = function ($pos, int $n) use ($invFreq) {   // cos, sin for n positions from $pos
            return rope_cos_sin(reshape(reshape($pos, [1]) + iota(1, 0, $n), [1, 1, $n]), $invFreq);
        };

        // the target model over the k + 1 tokens
        $x = reshape(take($embT, $tokens, 0), [1, $t, $hid]);
        [$cos, $sin] = $rope($position, $t);
        $out = [];
        $defer = [];
        foreach ($this->layerTypes() as $l => $type) {
            $r = $x;
            $n = $this->norm($x, "layers.$l.input_layernorm.weight");
            if ($type === 'linear_attention') {
                $dl = [];
                [$mix, $new] = $this->linearAttention($l, $n, $state, $t, $dl);
                $defer[$l] = $dl;
            } else {
                [$mix, $new] = $this->fullAttention($l, $n, $state, $cos, $sin, $position, $t);
                foreach ($new as $name => $e) {
                    $out["out.$name"] = $e;
                }
            }
            $x = $r + $mix;
            $r = $x;
            $n = $this->norm($x, "layers.$l.post_attention_layernorm.weight");
            $x = $r + $this->linear(silu($this->linear($n, "layers.$l.mlp.gate_proj")) * $this->linear($n, "layers.$l.mlp.up_proj"), "layers.$l.mlp.down_proj");
        }
        $hidden = $this->norm($x, 'norm.weight');                                                 // [1, T, H]: the input of the head, and of the MTP layer
        // the greedy token: topk(.., 1) is argmax with the same ties (the lower index wins), and a fast kernel (onnxruntime's TopK) where argmax's reductions over the vocabulary are slow
        $greedy = fn($logits) => topk($logits, 1, -1)[1];
        $p = reshape($greedy(matmul($hidden, $headW)), [$t]);                                    // the prediction after each token

        // how many drafts are accepted: the longest prefix of d_1..d_k equal to p_0..p_{k-1}; or `fixed`
        $acc = null;
        $run = null;
        for ($i = 0; $i < $k; $i++) {
            $e = cast(equal(slice($tokens, [[$i + 1, $i + 2]]), slice($p, [[$i, $i + 1]])), DType::Int64);
            $run = $run === null ? $e : $run * $e;
            $acc = $acc === null ? $run : $acc + $run;
        }
        $acc ??= cast(iota(1, 0, 1), DType::Int64) * 0;
        $m = where(less($fixed, 0), $acc, $fixed);                                               // [1]
        $keep = less(iota(1, 0, $t), $m + 1);                                                      // [T]: the tokens that stay

        // the linear attention states after the first m + 1 tokens
        ['hv' => $hv, 'ck' => $ck] = $this->dims();
        foreach ($defer as $l => $dl) {
            $mask = reshape(cast($keep, DType::Float32), [1, $t, 1]);
            [, $s] = gated_delta_rule_chunk($dl['q'], $dl['k'], $dl['v'], $dl['g'] * $mask, $dl['beta'] * $mask, $state["ssm.$l"]);
            $out["out.ssm.$l"] = $s;
            $out["out.conv.$l"] = take($dl['window'], reshape($m + 1, [1]) + iota(1, 0, $ck - 1), 2);   // the last K-1 inputs up to token m
        }

        // the MTP layer over the k + 1 rows: row i is the token after token i (the accepted draft, or p_m) with the hidden state of token i
        $next = where(less(iota(1, 0, $t), $m), concat([slice($tokens, [[1, $t]]), take($p, $m, 0)], 0), take($p, $m, 0));   // [T]: d_{i+1} before row m, p_m at row m (rows past m are not used)
        $mtp = function ($tok, $hiddenIn, $pos, int $n) use ($embT, $hid, $rope, $state, &$out) {
            $saved = $this->prefix;
            $this->prefix = '';
            $e = $this->norm(reshape(take($embT, $tok, 0), [1, $n, $hid]), 'mtp.pre_fc_norm_embedding.weight');
            $h = $this->norm($hiddenIn, 'mtp.pre_fc_norm_hidden.weight');
            $x = $this->linear(concat([$e, $h], 2), 'mtp.fc');
            [$cos, $sin] = $rope($pos, $n);
            $st = ['k.mtp' => $out['out.k.mtp'] ?? $state['k.mtp'], 'v.mtp' => $out['out.v.mtp'] ?? $state['v.mtp']];
            $r = $x;
            [$mix, $new] = $this->fullAttention(0, $this->norm($x, 'mtp.layers.0.input_layernorm.weight'), $st, $cos, $sin, $pos, $n, 'mtp.layers.0.self_attn.', 'mtp');
            $out['out.k.mtp'] = $new['k.mtp'];
            $out['out.v.mtp'] = $new['v.mtp'];
            $x = $r + $mix;
            $nn = $this->norm($x, 'mtp.layers.0.post_attention_layernorm.weight');
            $x = $x + $this->linear(silu($this->linear($nn, 'mtp.layers.0.mlp.gate_proj')) * $this->linear($nn, 'mtp.layers.0.mlp.up_proj'), 'mtp.layers.0.mlp.down_proj');
            $y = $this->norm($x, 'mtp.norm.weight');
            $this->prefix = $saved;
            return $y;
        };
        $hm = $mtp($next, $hidden, $position, $t);                                                // [1, T, H]
        $h = take($hm, $m, 1);                                                                    // row m: [1, 1, H]
        $drafts = [];
        for ($j = 1; $j <= $k; $j++) {
            $dj = reshape($greedy(matmul($h, $headW)), [1]);
            $drafts[] = $dj;
            if ($j < $k) {
                $h = $mtp($dj, $h, $position + $m + $j, 1);
            }
        }
        return new Graph(['p' => $p, 'm' => $m, 'pm' => concat([$p, $m], 0), 'next.tokens' => concat([take($p, $m, 0), ...$drafts], 0), 'next.position' => $position + $m + 1] + $out);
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
        $pending = null;   // the MLP output of the last layer, added to the residual stream by the next norm (add_rms_norm: one kernel)
        foreach ($this->layerTypes() as $l => $type) {
            if ($pending === null) {
                $n = $this->norm($x, "layers.$l.input_layernorm.weight");
            } else {
                [$n, $x] = $this->addNorm($x, $pending, "layers.$l.input_layernorm.weight");
            }
            [$mix, $new] = $type === 'linear_attention' ? $this->linearAttention($l, $n, $state, $t) : $this->fullAttention($l, $n, $state, $cos, $sin, $position, $t);
            foreach ($new as $name => $e) {
                $out["out.$name"] = $e;
            }
            [$n, $x] = $this->addNorm($x, $mix, "layers.$l.post_attention_layernorm.weight");
            $pending = $this->linear(silu($this->linear($n, "layers.$l.mlp.gate_proj")) * $this->linear($n, "layers.$l.mlp.up_proj"), "layers.$l.mlp.down_proj");
        }
        if (!$head) {
            return new Graph($out);
        }
        [$x] = $this->addNorm($x, $pending, 'norm.weight');
        $headW = $this->weights->converted($this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName(), $this->dtype);
        $logits = cast(reshape(matmul($x, permute_dims($headW, [1, 0])), [1, $this->vocabSize()]), DType::Float32);
        $extra = [];
        if ($sampleK > 0) {
            [$extra['top.values'], $extra['top.indices']] = topk($logits, $sampleK, -1);
        }
        return new Graph(['logits' => $logits, 'next' => argmax($logits, -1)] + $extra + $out);
    }
}
