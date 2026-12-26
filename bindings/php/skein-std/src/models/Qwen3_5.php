<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{DType, Tensor};
use Skein\{AddRmsNorm, Arange, Argmax, Attention, AttentionKv, Cast, CausalConv1d, Checkpoint, Concat, Cos, Equal, Exp, Expression, Full, GatedDeltaRule, Graph, Input, Iota, Less, MatMul, Neg, Permute, Reshape, RmsNorm, Rope, RopeTables, SetRows, Sigmoid, Silu, Sin, Slice, Softplus, Sum, Take, Topk, Where};

/**
 * Qwen3.5 (text): a hybrid of gated delta-rule linear attention layers (a short causal convolution and a recurrent matrix state per layer) and full attention layers (grouped query
 * attention with an output gate, QK norm and partial rotary embeddings), a SwiGLU MLP, and RMSNorm with the (1 + weight) convention. The vision tower is QwenVision's; the multi-token-prediction head drafts in speculative().
 *
 * Every layer type is plain operations with its state in and out of the graph: the key/value caches [1, Hk, MAX, D], the convolution state [1, conv_dim, K-1] and the delta-rule state
 * [1, Hv, Dk, Dv] (Float32). decoder() takes T tokens: gated_delta_rule and causal_conv1d choose their form for T (the recurrent one for a token, the chunked one for a
 * chunk) inside the operation, attention_kv attends the T tokens against the cache.
 *
 * The multimodal rotary embedding (M-RoPE) has three position components (time, row, column); for text all three are the position of the token, which is the ordinary rotary embedding:
 * decoder() takes the position. mropeDecoder() takes the three components of every token instead (rope_positions), for a prompt with images (QwenVision::prompt()).
 */
class Qwen3_5 extends CausalLM
{
    use RoutedExperts;

    /**
     * Qwen3.5-MoE (a configuration with num_experts: the 35B-A3B): the routed experts (RoutedExperts) plus the shared expert, a SwiGLU MLP of its own
     * (mlp.shared_expert.*), times the sigmoid of its gate (mlp.shared_expert_gate: one row of [hidden]). Without num_experts the SwiGLU MLP.
     */
    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        if (!isset($this->config['num_experts'])) {
            return parent::mlp($x, $p);
        }
        $gate = new Reshape($this->held($this->prefix . $p . 'shared_expert_gate.weight'), [1, 1, $this->hiddenSize()]);
        return $this->routedExperts($x, $p) + parent::mlp($x, $p . 'shared_expert.') * new Sigmoid(new Sum($x * $gate, -1, true));
    }

    /**
     * (ternary round 3) A checkpoint whose value heads are in the grouped order (Hugging Face's: value head j reads key head j / (Hv / Hk)) as the same
     * model with them in the tiled order (value head i Hk + h reads key head h: llama.cpp's GGUF order, linear_value_order "tiled"), through
     * Weights::reordered(): every value-head slice of the linear attention layers moves with its head (the v rows of in_proj_qkv and conv1d, in_proj_z,
     * in_proj_a, in_proj_b, A_log or A, dt_bias, out_proj's input columns; norm.weight is per feature of a head, shared). The model is the same function;
     * the delta rule then reads the Hk key heads tiled over the value heads, which ggml-cuda runs on its tensor-core form for a chunk (the grouped order
     * repeats each key head Hv / Hk times and does not). The reordered tensors are take() expressions over the file's tensors, which libskein computes
     * once as weights of their own (parameter folding; a skein-node computes them from its own copy of the file); with SKEIN_NO_FOLD=1 the checkpoint
     * keeps the grouped order. 4-bit compressed-tensors
     * weights are reordered through their stored parts. Unchanged: a configuration with the order already given, Hv = Hk, and a checkpoint with a
     * slice the reorder cannot take (a layout libskein reads whole, a quantisation group across two heads). @return array{Weights, array} the weights and configuration
     */
    public static function tiled(\Skein\safetensors\Weights $w, array $config, string $prefix): array
    {
        $hv = (int)($config['linear_num_value_heads'] ?? 0);
        $hk = (int)($config['linear_num_key_heads'] ?? 0);
        // (ternary round 5) the reorder is graph operations that libskein folds into weights of their own; with folding off (SKEIN_NO_FOLD=1) they
        // would run at every step (and a backend without sub-byte reshapes, ggml, could not run the 4-bit parts'): the grouped order stays
        if (isset($config['linear_value_order']) || $hk < 1 || $hv === $hk || $hv % $hk || (getenv('SKEIN_NO_FOLD') ?: '0') !== '0') return [$w, $config];
        $dv = (int)$config['linear_value_head_dim'];
        $lead = 2 * $hk * (int)$config['linear_key_head_dim'];   // the q and k features before the v ones in in_proj_qkv and conv1d
        $r = intdiv($hv, $hk);
        $heads = [];
        for ($i = 0; $i < $r; $i++) for ($h = 0; $h < $hk; $h++) $heads[] = $h * $r + $i;
        $orders = [];
        // $name's axis holds $lead features, then $hv heads of $per features each: its order in blocks of a head's elements (a stored part packs or groups features: as many elements as the axis has)
        $add = function (string $name, int $axis, int $lead, int $per) use ($w, $hv, $heads, &$orders): bool {
            if (!$w->has($name) || $w->layout($name) !== null || $w->quantFormat($name) !== null) return false;
            $n = $w->shape($name)[$axis] ?? 0;
            $features = $lead + $hv * $per;
            if ($n < 1 || ($per * $n) % $features || $lead % $per) return false;
            $before = intdiv($lead, $per);
            $orders[$name] = [$axis, intdiv($per * $n, $features), [...($before ? range(0, $before - 1) : []), ...array_map(fn($j) => $before + $j, $heads)]];
            return true;
        };
        $linear = fn(string $p, int $axis, int $lead, int $per) => $w->has("$p.weight_packed")
            ? $add("$p.weight_packed", $axis, $lead, $per) && $add("$p.weight_scale", $axis, $lead, $per) && (!$w->has("$p.weight_zero_point") || $add("$p.weight_zero_point", $axis, $lead, $per))
            : $add("$p.weight", $axis, $lead, $per);
        foreach ($config['layer_types'] ?? [] as $l => $type) {
            if ($type !== 'linear_attention') continue;
            $p = "{$prefix}layers.$l.linear_attn.";
            $ok = $linear($p . 'in_proj_qkv', 0, $lead, $dv) && $linear($p . 'in_proj_z', 0, 0, $dv) && $linear($p . 'in_proj_a', 0, 0, 1) && $linear($p . 'in_proj_b', 0, 0, 1)
                && $linear($p . 'out_proj', 1, 0, $dv) && $add($p . 'conv1d.weight', 0, $lead, $dv) && $add($p . 'dt_bias', 0, 0, 1)
                && ($add($p . 'A_log', 0, 0, 1) || $add($p . 'A', 0, 0, 1));
            if (!$ok) return [$w, $config];
        }
        return $orders ? [$w->reordered($orders), ['linear_value_order' => 'tiled'] + $config] : [$w, $config];
    }

    /**
     * The configuration may also say how llama.cpp's GGUF files hold the weights (Skein\gguf\Weights::config()): norm_offset false (the norms hold 1 + w),
     * linear_value_order "tiled" (value head j reads key head j mod Hk, instead of j / (Hv / Hk)), and the decay A itself (linear_attn.A) instead of A_log.
     */
    public function __construct(\Skein\safetensors\Weights $weights, array $config, DType $dtype = DType::Float32, string $prefix = 'model.language_model.',
        ?DType $cacheDtype = null, string $numerics = 'exact', ?\Skein\Project $project = null, ?string $name = null, string $rank = 'normal',
        int|string|null $slots = null, ?string $devices = null, array $settings = [], ?DType $weightDtype = null)
    {
        parent::__construct($weights, $config, $dtype, $prefix, $cacheDtype, $numerics, $project, $name, $rank, $slots, $devices, $settings, $weightDtype);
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

    protected function dims(): array
    {
        $c = $this->config;
        return [
            'hk' => (int)$c['linear_num_key_heads'], 'hv' => (int)$c['linear_num_value_heads'], 'dk' => (int)$c['linear_key_head_dim'], 'dv' => (int)$c['linear_value_head_dim'],
            'ck' => (int)$c['linear_conv_kernel_dim'],
        ];
    }

    /** @return array{int, int, float} head dimension, rotary dimension, theta */
    protected function rope(): array
    {
        $c = $this->config;
        $rp = $c['rope_parameters'] ?? [];
        $d = (int)($c['head_dim'] ?? intdiv($this->hiddenSize(), (int)$c['num_attention_heads']));
        $factor = (float)($rp['partial_rotary_factor'] ?? $c['partial_rotary_factor'] ?? 1.0);
        return [$d, (int)($d * $factor), (float)($rp['rope_theta'] ?? $c['rope_theta'] ?? 10000.0)];
    }

    public function stateSpec(int $maxLen): array
    {
        if ($this->recipe) return $this->recipeStateSpec($maxLen, $this->stateDtype);
        $c = $this->config;
        ['hv' => $hv, 'hk' => $hk, 'dk' => $dk, 'dv' => $dv, 'ck' => $ck] = $this->dims();
        [$d] = $this->rope();
        $spec = [];
        foreach ($this->layerTypes() as $l => $type) {
            if ($type === 'linear_attention') {
                $spec["conv.$l"] = [$this->dtype, [1, 2 * $hk * $dk + $hv * $dv, $ck - 1]];
                $spec["ssm.$l"] = [$this->stateDtype, [1, $hv, $dk, $dv]];
            } else {
                $spec["k.$l"] = $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape((int)$c['num_key_value_heads'], $maxLen, $d)];
            }
        }
        return $spec;
    }

    /** RMSNorm of Qwen3.5: statistics and the product with (1 + weight) in Float32, rounded once */
    protected function norm(Expression|Tensor $x, string $name): Expression
    {
        return new RmsNorm($x, $this->weights->converted($this->prefix . $name, DType::Float32), (float)($this->config['rms_norm_eps'] ?? 1e-6), offset: $this->config['norm_offset'] ?? true);
    }

    /** rms_norm($x + $residual) with the model's norm $name, and the sum: one kernel where the backend has it */
    private function addNorm(Expression|Tensor $x, Expression|Tensor $residual, string $name): array
    {
        $n = new AddRmsNorm($x, $residual, $this->weights->converted($this->prefix . $name, DType::Float32), (float)($this->config['rms_norm_eps'] ?? 1e-6), offset: $this->config['norm_offset'] ?? true);
        return [$n, $n->sum];
    }

    /** the batch form of decoder() while it is built (slot pools): the number of rows (dim(tokens, 0)) and the slots input; 1 and null otherwise */
    protected int|Expression $rows = 1;
    protected ?Input $slotsIn = null;
    protected ?Input $positionsIn = null;
    /** (compiler 4, item 1+4) the flat token batch while it is built (flatDecoder()): the sequences' rows R and their starts [R + 1]; 0 and null otherwise */
    protected int $flatRows = 0;
    protected ?Input $startsIn = null;

    /** a recurrent state of a layer: the slots' rows of its pool in the batch form, zero for a row at position 0 (a new sequence starts from nothing) */
    protected function stateOf(array $state, string $name): Expression|Tensor
    {
        if ($this->slotsIn === null) return $state[$name];
        $fresh = new Reshape(new Equal($this->positionsIn, 0), [$this->flatRows ?: $this->rows, ...array_fill(0, $state[$name]->ndim - 1, 1)]);
        return new Where($fresh, $state[$name]->dtype === DType::Int64 ? new Full([], 0, DType::Int64) : 0.0, new Take($state[$name], $this->slotsIn, 0));   // (an integer state: Qwen4Exp's token history)
    }

    /** a new recurrent state: written into the slots of its pool in the batch form */
    protected function writeState(array $state, string $name, Expression $value): Expression
    {
        return $this->slotsIn !== null ? new SetRows($state[$name], $this->slotsIn, $value) : $value;
    }

    /** the products of the gated delta rule layer's input: the qkv rows, z, beta's b and the decay's a (Qwen4Exp: from the merged products of its files) */
    protected function gdnInputs(Expression|Tensor $x, string $p, int|Expression $nb, int|Expression $t, int $hv, int $dv): array
    {
        return [$this->linear($x, $p . 'in_proj_qkv'), new Reshape($this->linear($x, $p . 'in_proj_z'), [$nb, $t, $hv, $dv]),
            new Reshape($this->linear($x, $p . 'in_proj_b'), [$nb, $t, $hv]), new Reshape($this->linear($x, $p . 'in_proj_a'), [$nb, $t, $hv])];
    }

    /** the activation of the output gate of the gated RMSNorm: silu (Qwen3.5), sigmoid (Qwen4Exp) */
    protected function gdnGate(Expression $z): Expression
    {
        return new Silu($z);
    }

    /** the gated delta rule layer for $t tokens ($x [B, T, hidden]). @return array{Expression, array<string, Expression>} the output and the new states */
    protected function linearAttention(int $l, Expression|Tensor $x, array $state, int|Expression $t, ?array &$defer = null): array
    {
        $nb = $this->rows;
        ['hv' => $hv, 'hk' => $hk, 'dk' => $dk, 'dv' => $dv, 'ck' => $ck] = $this->dims();
        $p = "layers.$l.linear_attn.";
        $keyDim = $hk * $dk;
        $valueDim = $hv * $dv;
        $convDim = 2 * $keyDim + $valueDim;
        $f = DType::Float32;
        $eps = (float)($this->config['rms_norm_eps'] ?? 1e-6);
        [$mixed, $z, $b, $a] = $this->gdnInputs($x, $p, $nb, $t, $hv, $dv);                // [1,T,convDim], [1,T,hv,dv], [1,T,hv], [1,T,hv]
        // the short causal convolution over the last K tokens (the state holds K-1 of them), through silu
        $convIn = $this->stateOf($state, "conv.$l");
        $conv = new CausalConv1d($mixed, $convIn, new Reshape($this->w($p . 'conv1d.weight'), [$convDim, $ck]), true, $this->startsIn);   // [1,T,convDim]
        $newConv = $conv->state;
        if ($this->validIn !== null) {   // (padded rows: the last K-1 valid inputs of [state; x], row b's from valid[b], as speculative() takes them after m + 1 tokens)
            $xin = new Permute($mixed, [0, 2, 1]);
            if ($xin->dtype !== $convIn->dtype) $xin = new Cast($xin, $convIn->dtype);   // (the state's dtype, as the convolution keeps it)
            $window = new Permute(new Concat([$convIn, $xin], 2), [0, 2, 1]);   // [B, K-1+T, convDim]
            $newConv = new Permute($this->takeFrom($window, $this->validIn, $ck - 1, $nb, [$convDim]), [0, 2, 1]);   // [B, convDim, K-1]
        }
        $q = new Reshape(new Slice($conv, [[null, null], [null, null], [0, $keyDim]]), [$nb, $t, $hk, $dk]);
        $k = new Reshape(new Slice($conv, [[null, null], [null, null], [$keyDim, 2 * $keyDim]]), [$nb, $t, $hk, $dk]);
        $v = new Reshape(new Slice($conv, [[null, null], [null, null], [2 * $keyDim, $convDim]]), [$nb, $t, $hv, $dv]);
        $beta = $this->cast(new Sigmoid($b), $f);                                                     // [1,T,hv]
        $decay = $this->weights->has($this->prefix . $p . 'A') ? $this->weights->converted($this->prefix . $p . 'A', $f) : new Neg(new Exp($this->weights->converted($this->prefix . $p . 'A_log', $f)));
        $dtBias = $this->weights->converted($this->prefix . $p . 'dt_bias', $f);
        $g = $decay * new Softplus($this->cast($a, $f) + $dtBias);                                    // [1,T,hv]
        if ($this->validIn !== null) {   // a padded token: no decay (g = 0, the log of the decay) and no update (beta = 0): the state goes through unchanged
            $real = new Reshape($this->validMask($nb, $t), [$nb, $t, 1]);
            $g = new Where($real, $g, 0.0);
            $beta = new Where($real, $beta, 0.0);
        }
        if (($this->config['linear_value_order'] ?? 'grouped') === 'tiled' && $hv !== $hk) {   // value head j reads key head j mod hk: the key heads repeated, one per value head
            $q = new Concat(array_fill(0, intdiv($hv, $hk), $q), 2);
            $k = new Concat(array_fill(0, intdiv($hv, $hk), $k), 2);
        }
        if ($defer !== null) {   // speculative: the state after the accepted tokens is made once their number is known (see speculative())
            $window = new Concat([$state["conv.$l"], new Permute($mixed, [0, 2, 1])], 2);    // [1,convDim,K-1+T]
            $defer = ['q' => $q, 'k' => $k, 'v' => $v, 'g' => $g, 'beta' => $beta, 'window' => $window];
        }
        $core = new GatedDeltaRule($q, $k, $v, $g, $beta, $this->stateOf($state, "ssm.$l"), starts: $this->startsIn);          // the key heads grouped over the value heads
        $s = $core->state;
        // gated RMSNorm: normalise over dv, scale by the weight (plain, not 1 + w), gate with silu(z), rounded once to the model's dtype
        $core = $this->cast(new RmsNorm($core, $this->weights->converted($this->prefix . $p . 'norm.weight', $f), $eps) * $this->gdnGate($this->cast($z, $f)), $this->dtype);
        $core = new Reshape($core, [$nb, $t, $valueDim]);
        return [$this->linear($core, $p . 'out_proj'), ["conv.$l" => $this->writeState($state, "conv.$l", $newConv), "ssm.$l" => $this->writeState($state, "ssm.$l", $s)]];
    }

    /** the full attention layer for $t tokens. @return array{Expression, array<string, Expression>} */
    protected function fullAttention(int $l, Expression|Tensor $x, array $state, $positions, $position, int|Expression $t, ?string $p = null, ?string $cacheKey = null): array
    {
        $c = $this->config;
        $p ??= "layers.$l.self_attn.";
        $ck = $cacheKey ?? (string)$l;
        $h = (int)$c['num_attention_heads'];
        $hk = (int)$c['num_key_value_heads'];
        [$d, $rd, $theta] = $this->rope();
        $rope = fn(Expression $x) => is_array($positions) ? new RopeTables($x, $positions[0], $positions[1], $rd) : new Rope($x, $positions, $theta, $rd);   // (mropeDecoder(): the cos and sin tables)
        $nb = $this->rows;
        $qg = new Reshape($this->linear($x, $p . 'q_proj'), [$nb, $t, $h, 2 * $d]);
        $q = new Slice($qg, [[null, null], [null, null], [null, null], [0, $d]]);
        $gate = new Reshape(new Slice($qg, [[null, null], [null, null], [null, null], [$d, null]]), [$nb, $t, $h * $d]);
        $q = new Permute($this->norm($q, $p . 'q_norm.weight'), [0, 2, 1, 3]);
        $k = new Permute($this->norm(new Reshape($this->linear($x, $p . 'k_proj'), [$nb, $t, $hk, $d]), $p . 'k_norm.weight'), [0, 2, 1, 3]);
        $v = $this->linear($x, $p . 'v_proj');
        if ($position === null) {   // (forward(): the T tokens attend to each other only)
            $vh = new Permute(new Reshape($v, [$nb, $t, $hk, $d]), [0, 2, 1, 3]);
            $a = new Reshape(new Permute(new Attention($rope($q), $rope($k), $vh, null, null, true), [0, 2, 1, 3]), [$nb, $t, $h * $d]);
            $kc = $vc = null;
        } else {
            $q = new Reshape(new Permute($rope($q), [0, 2, 1, 3]), [$nb, $t, $h * $d]);
            $k = new Reshape(new Permute($rope($k), [0, 2, 1, 3]), [$nb, $t, $hk * $d]);
            [$a, $kc, $vc] = $this->cachedAttention($l, $x, $q, $k, $v, $state, $ck, $positions, $position, $h, $hk, $t);
        }
        $a = $a * new Sigmoid($gate);
        return [$this->linear($a, $p . 'o_proj'), ["k.$ck" => $kc, "v.$ck" => $vc]];
    }

    /**
     * The attention of a full attention layer over its key/value cache: $q [B, T, h*d] and $k [B, T, hk*d] have their rotation, $v is the plain product, $x the layer's input.
     * Qwen4Exp's sparse-attention indexer replaces it. @return array{Expression, Expression, Expression} the attention [B, T, h*d] and the new key and value caches
     */
    protected function cachedAttention(int $l, Expression|Tensor $x, Expression $q, Expression $k, Expression $v, array $state, string $ck, $positions, $position, int $h, int $hk, int|Expression $t): array
    {
        $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$ck"], $state["v.$ck"], $position, $h, $hk, null, 0, $this->cacheLayout, $this->slotsIn, starts: $this->startsIn);
        return [$a, $a->kCache, $a->vCache];
    }

    /** whether the checkpoint has the multi-token-prediction head (mtp.*): speculative() drafts with it */
    public function hasMtp(): bool
    {
        return $this->weights->has('mtp.fc.weight') && ($this->config['mtp_num_hidden_layers'] ?? 0) >= 1;
    }

    /** the states of speculative(): those of decoder() and the key/value caches of the MTP layer (k.mtp, v.mtp) */
    public function speculativeStateSpec(int $maxLen): array
    {
        $c = $this->config;
        [$d] = $this->rope();
        $kv = [$this->cacheDtype, $this->cacheShape((int)$c['num_key_value_heads'], $maxLen, $d)];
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
     *
     * $draft: the GGUF block format the MTP layer's dense weights are read in (Weights::asBlocks(); null: as the checkpoint has them) when the model's
     * numerics let a block-quantised weight's product run on the blocks ('mixed', 'auto').
     */
    public function speculative(int $maxLen, int $k, ?string $draft = 'q4_k'): Graph
    {
        if (!$this->hasMtp()) {
            throw new \RuntimeException('This checkpoint has no multi-token-prediction head (mtp.*)');
        }
        // (round 98) the MTP layer's dense weights as 4-bit blocks: its drafts are checked by the model, so they change how many are accepted, never a token
        if ($draft !== null && in_array($this->numerics, ['mixed', 'auto'], true)) {
            foreach ($this->weights->names() as $n) {
                if (str_starts_with($n, 'mtp.') && count($sh = $this->weights->shape($n)) === 2 && end($sh) % 256 === 0 && $sh[0] >= 256) {
                    $this->weights->asBlocks($n, $draft);
                }
            }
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
        $headW = new Permute($this->held($this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName()), [1, 0]);
        [$d, $rd, $theta] = $this->rope();
        $rope = fn($pos, int $n) => new Reshape($pos, [1]) + new Iota(1, 0, $n);   // n positions from $pos

        // the target model over the k + 1 tokens
        $x = new Reshape($this->embedding($tokens), [1, $t, $hid]);
        $positions = $rope($position, $t);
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
                [$mix, $new] = $this->fullAttention($l, $n, $state, $positions, $position, $t);
                foreach ($new as $name => $e) {
                    $out["out.$name"] = $e;
                }
            }
            $x = $r + $mix;
            $r = $x;
            $n = $this->norm($x, "layers.$l.post_attention_layernorm.weight");
            $x = $r + $this->mlp($n, "layers.$l.mlp.");
        }
        $hidden = $this->norm($x, 'norm.weight');                                                 // [1, T, H]: the input of the head, and of the MTP layer
        // the greedy token: the top 1 is argmax with the same ties (the lower index wins), (ggml finds it with its argmax)
        $greedy = fn($logits) => (new Topk($logits, 1, -1))->indices;
        $p = new Reshape($greedy(new MatMul($hidden, $headW)), [$t]);                                    // the prediction after each token

        // how many drafts are accepted: the longest prefix of d_1..d_k equal to p_0..p_{k-1}; or `fixed`
        $acc = null;
        $run = null;
        for ($i = 0; $i < $k; $i++) {
            $e = new Cast(new Equal(new Slice($tokens, [[$i + 1, $i + 2]]), new Slice($p, [[$i, $i + 1]])), DType::Int64);
            $run = $run === null ? $e : $run * $e;
            $acc = $acc === null ? $run : $acc + $run;
        }
        $acc ??= new Cast(new Iota(1, 0, 1), DType::Int64) * 0;
        $m = new Where(new Less($fixed, 0), $acc, $fixed);                                               // [1]
        $keep = new Less(new Iota(1, 0, $t), $m + 1);                                                      // [T]: the tokens that stay

        // the linear attention states after the first m + 1 tokens
        ['hv' => $hv, 'ck' => $ck] = $this->dims();
        foreach ($defer as $l => $dl) {
            $mask = new Reshape(new Cast($keep, DType::Float32), [1, $t, 1]);
            $out["out.ssm.$l"] = (new GatedDeltaRule($dl['q'], $dl['k'], $dl['v'], $dl['g'] * $mask, $dl['beta'] * $mask, $state["ssm.$l"]))->state;
            $out["out.conv.$l"] = new Take($dl['window'], new Reshape($m + 1, [1]) + new Iota(1, 0, $ck - 1), 2);   // the last K-1 inputs up to token m
        }

        // the MTP layer over the k + 1 rows: row i is the token after token i (the accepted draft, or p_m) with the hidden state of token i
        $next = new Where(new Less(new Iota(1, 0, $t), $m), new Concat([new Slice($tokens, [[1, $t]]), new Take($p, $m, 0)], 0), new Take($p, $m, 0));   // [T]: d_{i+1} before row m, p_m at row m (rows past m are not used)
        $mtp = function ($tok, $hiddenIn, $pos, int $n) use ($hid, $rope, $state, &$out) {
            $emb = $this->embedding($tok);   // (the model's table: before the prefix is cleared for the mtp.* names)
            $saved = $this->prefix;
            $this->prefix = '';
            $e = $this->norm(new Reshape($emb, [1, $n, $hid]), 'mtp.pre_fc_norm_embedding.weight');
            $h = $this->norm($hiddenIn, 'mtp.pre_fc_norm_hidden.weight');
            $x = $this->linear(new Concat([$e, $h], 2), 'mtp.fc');
            $st = ['k.mtp' => $out['out.k.mtp'] ?? $state['k.mtp'], 'v.mtp' => $out['out.v.mtp'] ?? $state['v.mtp']];
            $r = $x;
            [$mix, $new] = $this->fullAttention(0, $this->norm($x, 'mtp.layers.0.input_layernorm.weight'), $st, $rope($pos, $n), $pos, $n, 'mtp.layers.0.self_attn.', 'mtp');
            $out['out.k.mtp'] = $new['k.mtp'];
            $out['out.v.mtp'] = $new['v.mtp'];
            $x = $r + $mix;
            $nn = $this->norm($x, 'mtp.layers.0.post_attention_layernorm.weight');
            $x = $x + $this->mlp($nn, 'mtp.layers.0.mlp.');
            $y = $this->norm($x, 'mtp.norm.weight');
            $this->prefix = $saved;
            return $y;
        };
        $hm = $mtp($next, $hidden, $position, $t);                                                // [1, T, H]
        $h = new Take($hm, $m, 1);                                                                    // row m: [1, 1, H]
        $drafts = [];
        for ($j = 1; $j <= $k; $j++) {
            $dj = new Reshape($greedy(new MatMul($h, $headW)), [1]);
            $drafts[] = $dj;
            if ($j < $k) {
                $h = $mtp($dj, $h, $position + $m + $j, 1);
            }
        }
        return $this->describe(new Graph(['p' => $p, 'm' => $m, 'pm' => new Concat([$p, $m], 0), 'next.tokens' => new Concat([new Take($p, $m, 0), ...$drafts], 0), 'next.position' => $position + $m + 1] + $out));
    }

    /** (compiler 4, item 1+4) the flat token batch's decoder: as Llama::flatDecoder() (tokens and tpos [1, N]; positions, slots [R], starts [R + 1], last [R]) */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        if ($this->recipe) return $this->recipeFlatDecoder($maxLen, $rows, $pool, $sampleK, $this->stateDtype);   // (the recipe's flat step)
        if ($this->validIn !== null) throw new \LogicException('flatDecoder(): not for a padded decoder');
        $this->flatRows = $rows;
        try {
            return $this->build($maxLen, null, true, true, $sampleK, false, $pool);
        } finally {
            $this->rows = 1;
            $this->flatRows = 0;
            $this->slotsIn = $this->positionsIn = $this->startsIn = null;
        }
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        if ($this->recipe) return $this->recipeDecoder($maxLen, $embedInGraph, $sampleK, $slots, $this->stateDtype);
        if ($slots <= 0) return $this->build($maxLen, null, $embedInGraph, true, $sampleK);
        try {
            return $this->build($maxLen, null, $embedInGraph, true, $sampleK, false, $slots);
        } finally {
            $this->rows = 1;
            $this->slotsIn = $this->positionsIn = null;
        }
    }

    /**
     * (no recipe) a padded token of a row leaves the gated delta rule's state as it is (its decay 1, its update 0: g = 0,
     * beta = 0, as speculative() treats its rejected drafts), the short convolution's state is the last K-1 valid inputs, a full attention layer's
     * key and value of a padded token are written past the valid ones (the next run's tokens write over them; the causal mask hides them), and the
     * logits are the last valid token's
     */
    public function padded(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): ?Graph
    {
        return $this->recipe ? null : $this->decoderWithValid($maxLen, $embedInGraph, $sampleK, $slots);
    }

    /**
     * decoder() for prompts with images (Generator::generate() with a MultimodalPrompt): the T tokens' embeddings in (embeds [1, T, hidden]: the
     * images' spliced in), their M-RoPE positions rope_positions (Int64 [3, T]: time, row, column) and the position in the caches (position),
     * the states in and out as decoder()'s. The rotary frequency i takes its angle from the component mrope_section gives it: interleaved
     * (mrope_interleaved, Qwen3.5: T H W T H W ..., then T) or in three runs (Qwen2-VL).
     */
    public function mropeDecoder(int $maxLen): Graph
    {
        if ($this->recipe) throw new \LogicException('mropeDecoder(): the model runs a recipe (withRecipe()); images are not implemented there');
        return $this->build($maxLen, null, false, true, 0, false, 0, true);
    }

    /**
     * (widen round 3) decoder() (one sequence) whose rotary position is the cache position plus the input rope_offset (Int64 [1]). After a prompt
     * with images the two differ: the positions after an image advance by its largest side, not by its tokens (MultimodalPrompt::shift()). The
     * Generator runs this graph for the rest of such a sequence, decoder() otherwise.
     */
    public function decoderWithRopeOffset(int $maxLen, bool $embedInGraph = true, int $sampleK = 0): Graph
    {
        if ($this->recipe) throw new \LogicException('decoderWithRopeOffset(): the model runs a recipe (withRecipe()); images are not implemented there');
        return $this->build($maxLen, null, $embedInGraph, true, $sampleK, false, 0, false, true);
    }

    /** the cos and sin tables [T, rotary dim] of M-RoPE positions [3, T] (mropeDecoder()) */
    private function mropeTables(Expression $pos3, int|Expression $t): array
    {
        [, $rd, $theta] = $this->rope();
        $rp = $this->config['rope_parameters'] ?? $this->config['rope_scaling'] ?? [];
        $sec = $rp['mrope_section'] ?? throw new \RuntimeException('The configuration has no mrope_section (rope_parameters): not a multimodal Qwen');
        $f = intdiv($rd, 2);
        $sel = array_fill(0, 3 * $f, 0.0);
        $inv = [];
        for ($i = 0; $i < $f; $i++) {
            $inv[] = 1.0 / $theta ** (2 * $i / $rd);
            if ($rp['mrope_interleaved'] ?? false) {
                $c = ($i % 3 === 1 && $i < 3 * $sec[1]) ? 1 : (($i % 3 === 2 && $i < 3 * $sec[2]) ? 2 : 0);
            } else {
                $c = $i < $sec[0] ? 0 : ($i < $sec[0] + $sec[1] ? 1 : 2);
            }
            $sel[$c * $f + $i] = 1.0;
        }
        $w = \Buffers\Tensor::fromArray(array_chunk($sel, $f), DType::Float32);                            // [3, F]: which component each frequency reads
        $ang = new Sum(new Reshape(new Cast($pos3, DType::Float32), [3, $t, 1]) * new Reshape(\Buffers\Tensor::fromArray($inv, DType::Float32), [1, 1, $f]) * new Reshape($w, [3, 1, $f]), 0);   // [T, F]
        $ang = new Concat([$ang, $ang], -1);
        return [new Cos($ang), new Sin($ang)];
    }

    public function checkpointable(): bool
    {
        return count($this->layerTypes()) > 1;
    }

    public function forward(int $seqLen, int $batch = 0): Graph
    {
        $t = $seqLen;
        if ($this->documentMask) throw new \LogicException('Qwen3_5::forward(): documentMask is not implemented (its linear attention would need its state reset per document)');
        if ($batch) throw new \LogicException('Qwen3_5::forward(): one sequence (no batch yet)');
        return $this->build($t, $t, true, true, 0, true);
    }

    /** $train: forward(): T tokens from position 0, the recurrent states zero (constants), no key/value caches (attention() with the causal mask), the logits of every token */
    /** $slots > 0: the batch form of decoder() over slot pools of that many sequences (CausalLM::decoder()) */
    private function build(int $maxLen, ?int $t, bool $embedInGraph, bool $head, int $sampleK = 0, bool $train = false, int $slots = 0, bool $mrope = false, bool $ropeOffset = false): Graph
    {
        $sym = $t === null;   // decoder(): T symbolic, the logits of the last token
        $flat = $this->flatRows;
        $position = $train ? null : ($slots ? new Input('positions', DType::Int64, [$flat ?: 'batch']) : new Input('position', DType::Int64, [1]));
        if ($slots) {
            $this->slotsIn = new Input('slots', DType::Int64, [$flat ?: 'batch']);
            $this->positionsIn = $position;
        }
        if ($flat) {   // (the flat token batch: one row of every sequence's tokens)
            $this->startsIn = new Input('starts', DType::Int64, [$flat + 1]);
            $token = new Input('tokens', DType::Int64, [1, 'tokens']);
            $this->rows = 1;
            $t = $token->shape[1];
            $x = $this->embedding($token);    // [1, N, hidden]
        } elseif ($embedInGraph) {
            $token = new Input('tokens', DType::Int64, $slots ? ['batch', 'seq'] : [$t ?? 'seq']);
            if ($slots) {
                $this->rows = $token->shape[0];
                $t = $token->shape[1];
                $x = $this->embedding($token);    // [B, T, hidden]
            } else {
                if ($sym) $t = $token->shape[0];
                $x = new Reshape($this->embedding($token), [1, $t, $this->hiddenSize()]);
            }
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, $t ?? 'seq', $this->hiddenSize()]);
            if ($slots) $this->rows = $x->shape[0];
            if ($sym) $t = $x->shape[1];
        }
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($train && (str_starts_with($name, 'k.') || str_starts_with($name, 'v.'))) continue;
            if ($slots) $shape[0] = $slots;   // a pool: one row per slot
            $state[$name] = $train ? new Full($shape, 0.0, $dt) : new Input($name, $dt, $shape);
        }
        [$d, $rd, $theta] = $this->rope();
        if ($flat) {   // each token's own position, [1, 1, N]
            $positions = new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t]);
        } elseif ($slots) {   // per row: its position + 0 .. T-1, [B, 1, T] (against q, k [B, H, T, D])
            $positions = new Reshape(new Reshape($position, [$this->rows, 1]) + new Arange(0, $t), [$this->rows, 1, $t]);
        } else {
            $positions = $train ? new Iota(1, 0, $t) : new Reshape($position, [1]) + ($sym ? new Arange(0, $t) : new Iota(1, 0, $t));     // [T]
        }
        $out = [];
        if ($ropeOffset) $positions = $positions + new Reshape(new Input('rope_offset', DType::Int64, [1]), [1]);
        if ($mrope) $positions = $this->mropeTables(new Input('rope_positions', DType::Int64, [3, 'seq']), $t);
        $pending = null;   // the MLP output of the last layer, added to the residual stream by the next norm (add_rms_norm: one kernel)
        foreach ($this->layerTypes() as $l => $type) {
            $layer = function (Expression $x, ?Expression $pending) use ($l, $type, &$state, $t, $positions, $position, $train, &$out): array {
                if ($pending === null) {
                    $n = $this->norm($x, "layers.$l.input_layernorm.weight");
                } else {
                    [$n, $x] = $this->addNorm($x, $pending, "layers.$l.input_layernorm.weight");
                }
                $n = $this->label($n, $l, 'attn_norm');
                [$mix, $new] = $type === 'linear_attention' ? $this->linearAttention($l, $n, $state, $t) : $this->fullAttention($l, $n, $state, $positions, $position, $t);
                $mix = $this->label($mix, $l, $type === 'linear_attention' ? 'linear_attn' : 'attn');
                foreach ($train ? [] : $new as $name => $e) {
                    $out["out.$name"] = $e;
                }
                [$n, $x] = $this->addNorm($x, $mix, "layers.$l.post_attention_layernorm.weight");
                return [$x, $this->label($this->mlp($this->label($n, $l, 'mlp_norm'), "layers.$l.mlp."), $l, 'mlp')];
            };
            if ($train && $this->checkpointLayers && $pending !== null) {   // the layer's inner values computed again in the backward pass
                ['x' => $x, 'p' => $pending] = (new Checkpoint(fn(array $c) => array_combine(['x', 'p'], $layer($c['x'], $c['p'])), ['x' => $x, 'p' => $pending]))->carries;
            } else {
                [$x, $pending] = $layer($x, $pending);
            }
        }
        if (!$head) {
            return $this->describe(new Graph($out));
        }
        if ($flat) {   // each sequence's last token (vLLM's logits_indices): [R, hidden]
            $last = new Input('last', DType::Int64, [$flat]);
            $x = new Take(new Reshape($x, [$t, $this->hiddenSize()]), $last, 0);
            $pending = new Take(new Reshape($pending, [$t, $this->hiddenSize()]), $last, 0);
            $t = $flat;
        } elseif ($sym) {   // the last token only: the last valid one (padded(): validIn)
            if ($this->validIn !== null) {
                $x = $this->takeFrom($x, $this->validIn - 1, 1, $this->rows, [$this->hiddenSize()]);
                $pending = $this->takeFrom($pending, $this->validIn - 1, 1, $this->rows, [$this->hiddenSize()]);
            } else {
                $x = new Take($x, new Reshape($t - 1, [1]), 1);
                $pending = new Take($pending, new Reshape($t - 1, [1]), 1);
            }
            $t = $slots ? $this->rows : 1;   // (the batch form: one row of logits per sequence)
        }
        [$x] = $this->addNorm($x, $pending, 'norm.weight');
        $x = \Skein\tap($x, 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $logits = \Skein\tap(new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), [$t, $this->vocabSize()]), DType::Float32), 'logits');   // (a GGUF's quantised head: the model's numerics)
        $extra = [];
        if ($sampleK > 0) {
            $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        }
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
