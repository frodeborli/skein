<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\DType;
use Skein\{Arange, Argmax, Attention, AttentionKv, Cast, Expression, Graph, Input, Iota, MatMul, NotEqual, Permute, Reshape, RmsNorm, Rope, Scan, Slice, Take, Topk};

/**
 * The Llama family: RMSNorm, rotary embeddings, grouped-query attention, a gated SiLU MLP (Llama 2/3, SmolLM2, Mistral, Qwen2/3 without the biases and the QK norm...). Weights as in
 * transformers: model.embed_tokens, model.layers.N.{input_layernorm, self_attn.{q,k,v,o}_proj, post_attention_layernorm, mlp.{gate,up,down}_proj}, model.norm, lm_head (absent when tied).
 */
class Llama extends CausalLM
{
    protected function embeddingName(): string
    {
        return $this->prefix . 'embed_tokens.weight';
    }

    /** every layer's weights dense and of the same names (a scan over them) */
    private function denseLayers(): bool
    {
        foreach ($this->weights->names() as $n) {
            if (!str_starts_with($n, $this->prefix . 'layers.0.')) continue;
            if ($this->weights->quantFormat($n) !== null || $this->weights->layout($n) !== null || !str_ends_with($n, '.weight') && !str_ends_with($n, '.bias')) return false;
            for ($l = 1; $l < $this->layers(); $l++) {
                $m = str_replace('layers.0.', "layers.$l.", $n);
                if (!$this->weights->has($m) || $this->weights->shape($m) !== $this->weights->shape($n)) return false;
            }
        }
        return method_exists($this->weights, 'stacked');
    }

    public function checkpointable(): bool
    {
        return $this->layers() > 1 && $this->denseLayers();
    }

    /**
     * (round 101) a bound on the magnitude of every key and value this model's attention writes to its caches, from its weights (null: a layout
     * this does not know). After a layer's RMSNorm the activation is g * u with |u| = sqrt(hidden) (u: the normalised row), so a key or value
     * element is at most max|g| * |its projection row| * sqrt(hidden) (Cauchy-Schwarz) plus its bias; a key normed per head (Qwen3's k_norm) at
     * most max|k_norm| * sqrt(head_dim); the rotary embedding turns pairs of key elements, so a key element at most sqrt(2) of its pair's bound,
     * times |rope_attn_factor| (LongRoPE's magnitude scale; the rotary scalings this builder takes, default, linear and llama3, change angles only).
     * Every term of the builder's keys and values up to the cache write is covered: the projections' biases (Qwen2, gpt-oss) are added as max|b|; a layout
     * with a term this does not model (a fused qkv_proj, a missing k_proj or v_proj: quantised or packed weights) gives null, never a guess.
     * (archs round 14) The same bound covers the hybrid and offset-norm families: a layer with no self-attention (a linear-attention, convolution or Mamba
     * layer: neither k_proj nor v_proj nor a fused projection) has no cache and is skipped; a layer whose keys and values are another layer's (Gemma 4) too;
     * a norm with an offset (Gemma, Qwen3.5: the weight is 1 + w, config norm_offset, $offsetDefault when absent) has gain |1 + w|; $vUnit: the values are
     * RMS-normalised without a weight (Gemma 4), at most sqrt(head_dim). load() keeps a model's caches in Float16 when this is within Float16's range
     * (the decode attention's Float16 pools), else in its own dtype (BFloat16), see kv_cache_dtype()
     */
    public static function kvBound(\Skein\safetensors\Weights $w, array $c, string $prefix = 'model.', bool $offsetDefault = false, bool $vUnit = false): ?float
    {
        $L = (int)($c['num_hidden_layers'] ?? 0);
        $hidden = (int)($c['hidden_size'] ?? 0);
        if ($L <= 0 || $hidden <= 0) return null;
        $hd = (int)($c['head_dim'] ?? intdiv($hidden, (int)($c['num_attention_heads'] ?? 1)));
        $off = (bool)($c['norm_offset'] ?? $offsetDefault);
        $out = [];
        for ($l = 0; $l < $L; $l++) {
            $p = "{$prefix}layers.$l.";
            $hasK = $w->has($p . 'self_attn.k_proj.weight'); $hasV = $w->has($p . 'self_attn.v_proj.weight');
            if (!$hasK && !$hasV && !$w->has($p . 'self_attn.qkv_proj.weight') && (!$w->has($p . 'self_attn.q_proj.weight') || $vUnit)) continue;   // (no self-attention here; Gemma 4: queries only, its keys and values are another layer's)
            if (!$hasK || !$w->has($p . 'input_layernorm.weight') || (!$hasV && !$vUnit)) return null;
            $f = fn(string $n) => new Cast($w->converted($p . $n, DType::Float32), DType::Float32);
            $gain = fn(string $n) => new \Skein\Max(new \Skein\Abs($off ? $f($n) + 1.0 : $f($n)), [0]);
            $g = $gain('input_layernorm.weight');
            $row = fn(string $n) => new \Skein\Max(new \Skein\Sqrt(new \Skein\Sum($f($n) * $f($n), [1])), [0]);
            $bias = fn(string $n) => $w->has($p . $n) ? new \Skein\Max(new \Skein\Abs($f($n)), [0]) : 0.0;
            $k = $w->has($p . 'self_attn.k_norm.weight') ? $gain('self_attn.k_norm.weight') * sqrt($hd)
                : $g * $row('self_attn.k_proj.weight') * sqrt($hidden) + $bias('self_attn.k_proj.bias');
            $out["k$l"] = $k * (M_SQRT2 * abs(rope_attn_factor($c)));
            if (!$vUnit) $out["v$l"] = $g * $row('self_attn.v_proj.weight') * sqrt($hidden) + $bias('self_attn.v_proj.bias');
        }
        if (!$out) return null;
        $cpu = array_values(array_filter(\Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cpu')))[0] ?? null;   // (the host's threads: the weights are in host memory)
        $r = ($cpu ? new \Skein\Project(backend: 'ggml', options: ['device' => $cpu], prefer: 'accuracy') : new \Skein\Project(backend: 'reference'))->compute(new Graph($out), []);
        return max(array_merge($vUnit ? [sqrt($hd)] : [], array_map(fn($t) => (float)$t->value, $r)));
    }

    private function layers(): int
    {
        return (int)$this->config['num_hidden_layers'];
    }

    private function heads(): int
    {
        return (int)$this->config['num_attention_heads'];
    }

    private function kvHeads(): int
    {
        return (int)($this->config['num_key_value_heads'] ?? $this->heads());
    }

    private function headDim(): int
    {
        return (int)($this->config['head_dim'] ?? intdiv($this->hiddenSize(), $this->heads()));
    }

    public function stateSpec(int $maxLen): array
    {
        $spec = [];
        for ($l = 0; $l < $this->layers(); $l++) {
            $spec["k.$l"] = [$this->cacheDtype, $this->cacheShape($this->kvHeads(), $maxLen, $this->headDim())];
            $spec["v.$l"] = [$this->cacheDtype, $this->cacheShape($this->kvHeads(), $maxLen, $this->headDim())];
        }
        return $spec;
    }


    public function forward(int $seqLen, int $batch = 0): Graph
    {
        $t = $seqLen;
        return $this->build($t, $t, true, true, 0, true, $batch);
    }


    /** $train: forward(): T tokens from position 0, no caches (attention() with the causal mask: the same attention), the logits of every token */
    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        return $this->build($maxLen, null, $embedInGraph, true, $sampleK, false, 0, $slots);
    }

    /**
     * (compiler 4, item 1+4) the flat token batch (vLLM's flat batch, FlashAttention's varlen): `tokens` [1, N] every sequence's tokens one after
     * another, `tpos` [1, N] each token's position; per sequence (R rows, a sequence of no tokens is padding) `positions` [R] its first token's
     * position, `slots` [R] its slot of the pools ($pool rows), `starts` [R + 1] where its tokens start, `last` [R] its last token (0 for padding).
     * One plan for every N up to the bound (withDimensions(['tokens' => ...])): a new mix of sequences is data, not a graph. Results: `logits`
     * [R, V] and `next` [R], the pools
     */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        return $this->build($maxLen, null, true, true, $sampleK, false, 0, $pool, $rows);
    }

    /** a padded token writes its key and value past the row's valid ones (the next run's tokens write over them, and the causal mask hides them from
     * the row's real tokens); the logits are the last valid token's */
    public function padded(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): ?Graph
    {
        return $this->decoderWithValid($maxLen, $embedInGraph, $sampleK, $slots);
    }

    /** $t null: T symbolic (decoder()), the logits of the last token only */
    /** $slots > 0: the batch form over slot pools (CausalLM::decoder()): `tokens` [batch, T] or `embeds` [batch, T, hidden], `positions` and `slots` [batch] */
    private function build(int $maxLen, ?int $t, bool $embedInGraph, bool $head, int $sampleK = 0, bool $train = false, int $batch = 0, int $slots = 0, int $flat = 0): Graph
    {
        $sym = $t === null;
        $b = max(1, $batch);   // (forward(): $batch sequences of T tokens)
        $c = $this->config;
        $eps = (float)($c['rms_norm_eps'] ?? 1e-5);
        $theta = (float)($c['rope_theta'] ?? ($c['rope_parameters']['rope_theta'] ?? 10000.0));
        $h = $this->heads();
        $hk = $this->kvHeads();
        $d = $this->headDim();
        $position = $train ? null : new Input($slots ? 'positions' : 'position', DType::Int64, [$flat ?: ($slots ? 'batch' : 1)]);
        $slotsIn = $slots ? new Input('slots', DType::Int64, [$flat ?: 'batch']) : null;
        $startsIn = $flat ? new Input('starts', DType::Int64, [$flat + 1]) : null;
        if ($flat) {   // (the flat token batch: one row of every sequence's tokens)
            $token = new Input('tokens', DType::Int64, [1, 'tokens']);
            [$b, $t] = [1, $token->shape[1]];
            $x = \Skein\tap($this->embedding($token), 'embed');   // [1, N, hidden]
        } elseif ($embedInGraph && $slots) {
            $token = new Input('tokens', DType::Int64, ['batch', 'seq']);
            [$b, $t] = [$token->shape[0], $token->shape[1]];
            $x = \Skein\tap($this->embedding($token), 'embed');   // [B, T, hidden]
        } elseif ($embedInGraph) {
            $token = new Input('tokens', DType::Int64, $batch ? [$batch, $t ?? 'seq'] : [$t ?? 'seq']);
            if ($sym) $t = $token->shape[0];
            $x = \Skein\tap(new Reshape($this->embedding($batch ? new Reshape($token, [$b * $t]) : $token), [$b, $t, $this->hiddenSize()]), 'embed');
        } else {
            $x = new Input('embeds', $this->dtype, [$slots ? 'batch' : 1, $t ?? 'seq', $this->hiddenSize()]);
            if ($slots) $b = $x->shape[0];
            if ($sym) $t = $x->shape[1];
        }
        if (($em = (float)($c['embedding_multiplier'] ?? 1.0)) != 1.0) $x = $x * $em;   // (Granite: the embeddings scaled)
        $state = [];
        foreach ($train ? [] : $this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;   // a pool: one row per slot
            $state[$name] = new Input($name, $dt, $shape);
        }
        if ($flat) {   // each token's own position, [1, 1, N]
            $positions = new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t]);
        } elseif ($slots) {   // per row: its position + 0 .. T-1, [B, 1, T] (against q, k [B, H, T, D])
            $positions = new Reshape(new Reshape($position, [$b, 1]) + new Arange(0, $t), [$b, 1, $t]);
        } else {
            $positions = $train ? new Iota(1, 0, $t) : new Reshape($position, [1]) + ($sym ? new Arange(0, $t) : new Iota(1, 0, $t));       // [T]
        }
        $docMask = null;
        if ($train && $this->documentMask) {   // packed documents: positions restart per document, attention stays inside a document
            $pos = new Input('positions', DType::Int64, $batch ? [$batch, $t] : [$t]);
            $seg = new Input('segments', DType::Int64, $batch ? [$batch, $t] : [$t]);
            $positions = $batch ? new Reshape($pos, [$b, 1, $t]) : $pos;
            $docMask = $batch ? new NotEqual(new Reshape($seg, [$b, 1, $t, 1]), new Reshape($seg, [$b, 1, 1, $t])) : new NotEqual(new Reshape($seg, [$t, 1]), new Reshape($seg, [1, $t]));   // masked: another document's keys
        }
        $pairs = (bool)($c['rope_interleaved'] ?? false);   // GGUF's llama weights: llama.cpp rotates adjacent pairs
        $scaling = [];
        if ($this->weights->has($this->prefix . 'rope_freqs.weight')) {   // Llama 3's scaled rotary frequencies (GGUF rope_freqs: a divisor per frequency, as llama.cpp applies it)
            $scaling['freq_factors'] = $this->weights->converted($this->prefix . 'rope_freqs.weight', DType::Float32);
        } elseif (!$this->weights->has($this->prefix . 'rope_factors_short.weight') && ($ff = rope_freq_factors($this->headDim(), $theta, $c['rope_scaling'] ?? $c['rope_parameters'] ?? null))) {   // the same from config.json (llama3), or linear scaling
            $scaling['freq_factors'] = $ff;
        }
        $long = $maxLen > (int)($c['original_max_position_embeddings'] ?? PHP_INT_MAX);   // Phi-3's LongRoPE: the short factors up to the original context, the long ones beyond
        if ($this->weights->has($this->prefix . ($long ? 'rope_factors_long.weight' : 'rope_factors_short.weight'))) {
            if (isset($scaling['freq_factors'])) throw new \RuntimeException('rope_freqs and LongRoPE factors together');
            $scaling['freq_factors'] = $this->weights->converted($this->prefix . ($long ? 'rope_factors_long.weight' : 'rope_factors_short.weight'), DType::Float32);
        }
        if (($af = rope_attn_factor($c)) != 1.0) $scaling['attn_factor'] = $af;   // (LongRoPE's magnitude scale of the rotated values)
        $out = [];
        $attnScale = isset($c['attention_multiplier']) ? (float)$c['attention_multiplier'] : null;   // (Granite)
        $rm = (float)($c['residual_multiplier'] ?? 1.0);   // (Granite: every block's output scaled before it is added)
        $layer = function (Expression $x, string $p, int $l) use ($rm, $attnScale, $b, $t, $h, $hk, $d, $eps, $theta, $pairs, $scaling, $positions, $position, $slotsIn, $startsIn, $docMask, $train, &$state, &$out): Expression {
            $r = $x;
            $n = $this->label(new RmsNorm($x, $this->w($p . 'input_layernorm.weight'), $eps, castBeforeScale: true), $l, 'attn_norm');
            if ($this->weights->has($this->real($this->prefix . $p . 'self_attn.qkv_proj.weight')) || $this->weights->has($this->real($this->prefix . $p . 'self_attn.qkv_proj.qweight'))) {   // one product for q, k and v (Phi-3)
                $qkv = $this->linear($n, $p . 'self_attn.qkv_proj');
                $q = new Reshape(new Slice($qkv, [[null, null], [null, null], [0, $h * $d]]), [$b, $t, $h, $d]);
                $k = new Reshape(new Slice($qkv, [[null, null], [null, null], [$h * $d, ($h + $hk) * $d]]), [$b, $t, $hk, $d]);
                $vf = new Slice($qkv, [[null, null], [null, null], [($h + $hk) * $d, ($h + 2 * $hk) * $d]]);
            } else {
                $q = new Reshape($this->linear($n, $p . 'self_attn.q_proj'), [$b, $t, $h, $d]);
                $k = new Reshape($this->linear($n, $p . 'self_attn.k_proj'), [$b, $t, $hk, $d]);
                $vf = null;
            }
            if ($this->weights->has($this->real($this->prefix . $p . 'self_attn.q_norm.weight'))) {   // Qwen3: RMSNorm of every head's query and key
                $q = new RmsNorm($q, $this->w($p . 'self_attn.q_norm.weight'), $eps, castBeforeScale: true);
                $k = new RmsNorm($k, $this->w($p . 'self_attn.k_norm.weight'), $eps, castBeforeScale: true);
            }
            $q = new Permute($this->label($q, $l, 'q'), [0, 2, 1, 3]);
            $k = new Permute($this->label($k, $l, 'k'), [0, 2, 1, 3]);
            $v = $this->label($vf ?? $this->linear($n, $p . 'self_attn.v_proj'), $l, 'v');
            if ($train) {   // the T tokens attend to each other only: no cache to write or read
                $vh = new Permute(new Reshape($v, [$b, $t, $hk, $d]), [0, 2, 1, 3]);
                $a = new Attention(new Rope($q, $positions, $theta, 0, $pairs, $scaling), new Rope($k, $positions, $theta, 0, $pairs, $scaling), $vh, $docMask, $attnScale, true);
                $a = new Reshape(new Permute($a, [0, 2, 1, 3]), [$b, $t, $h * $d]);
            } else {
                $q = new Reshape(new Permute(new Rope($q, $positions, $theta, 0, $pairs, $scaling), [0, 2, 1, 3]), [$b, $t, $h * $d]);
                $k = new Reshape(new Permute(new Rope($k, $positions, $theta, 0, $pairs, $scaling), [0, 2, 1, 3]), [$b, $t, $hk * $d]);
                $a = new AttentionKv($q, $this->toCache($k), $this->toCache($v), $state["k.$l"], $state["v.$l"], $position, $h, $hk, $attnScale, 0, $this->cacheLayout, $slotsIn, starts: $startsIn);   // [B,T,h*d]; the caches are written in place where the backend can
                [$out["out.k.$l"], $out["out.v.$l"]] = [$a->kCache, $a->vCache];
            }
            $ao = $this->label($this->linear($this->label($a, $l, 'attention'), $p . 'self_attn.o_proj'), $l, 'attn');
            $x = $r + ($rm != 1.0 ? $ao * $rm : $ao);
            $r = $x;
            $n = $this->label(new RmsNorm($x, $this->w($p . 'post_attention_layernorm.weight'), $eps, castBeforeScale: true), $l, 'mlp_norm');
            $mo = $this->label($this->mlp($n, $p . 'mlp.'), $l, 'mlp');
            return $this->label($r + ($rm != 1.0 ? $mo * $rm : $mo), $l, 'out');
        };
        $stack = $train && $this->layers() > 1 && $this->denseLayers();
        if ($stack && ($this->scanLayers || $this->checkpointLayers)) {   // one loop over the stacked layers (the body: layer "*")
            $x = (new Scan(function (array $c, callable $row) use ($layer) {
                $this->row = \Closure::fromCallable($row);
                try { return [['x' => $layer($c['x'], 'layers.*.', -1)], []]; } finally { $this->row = null; }
            }, ['x' => $x], $this->layers(), false, $this->checkpointLayers))->carries['x'];
        } elseif ($stack && $this->weights instanceof \Skein\train\Parameters) {   // trained weights stacked (one AdamW update per kind of weight), each layer its row
            for ($l = 0; $l < $this->layers(); $l++) {
                $this->row = \Closure::fromCallable(fn($s) => new Reshape(new Slice($s, [[$l, $l + 1]]), array_slice($s->shape->toArray(), 1)));
                try { $x = $layer($x, 'layers.*.', $l); } finally { $this->row = null; }
            }
        } else {
            for ($l = 0; $l < $this->layers(); $l++) $x = $layer($x, "layers.$l.", $l);
        }
        if (!$head) {
            return $this->describe(new Graph($out));
        }
        if ($flat) {   // each sequence's last token's logits (vLLM's logits_indices): [R, hidden]
            $x = new Take(new Reshape($x, [$t, $this->hiddenSize()]), new Input('last', DType::Int64, [$flat]), 0);
            $t = $flat;
        } elseif ($sym) {   // the last token's logits only (the batch form: one row of logits per sequence); the last valid one's (padded(): validIn)
            $x = $this->validIn !== null ? $this->takeFrom($x, $this->validIn - 1, 1, $b, [$this->hiddenSize()]) : new Take($x, new Reshape($t - 1, [1]), 1);
            $t = $slots ? $b : 1;
        }
        $x = \Skein\tap(new RmsNorm($x, $this->w('norm.weight'), $eps, castBeforeScale: true), 'norm');
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $headW = $this->held($headName);
        $lshape = $batch ? [$batch, $t, $this->vocabSize()] : [$t, $this->vocabSize()];
        $logits = $this->productDtype
            ? new Cast(new Reshape(new MatMul(new Cast($x, $this->productDtype), new Permute(new Cast($headW, $this->productDtype), [1, 0])), $lshape), DType::Float32)
            : new Cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($headW, [1, 0])), $lshape), DType::Float32);
        $extra = [];
        if ($sampleK > 0) {
            $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        }
        if (($ls = (float)($c['logits_scaling'] ?? 1.0)) != 1.0) $logits = $logits / $ls;   // (Granite)
        $logits = \Skein\tap($logits, 'logits');
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
