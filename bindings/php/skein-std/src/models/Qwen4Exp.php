<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{DType, Tensor};
use Skein\{Abs, Arange, Argmax, BitwiseXor, Cast, Concat, Equal, Expression, Full, Graph, Input, Less, MatMul, Mul, Neg, Permute, Remainder, Reshape, RmsNorm, Sigmoid, Silu, Slice, Sqrt, Sum, Take, Topk, Maximum, Where};

/**
 * Qwen4 (llama.cpp's qwen4exp: Qwen4-35B-A3B, Qwen3.8-Flash-Next; text): Qwen3.5-MoE's layers (gated delta rule and gated full attention layers, routed experts and a
 * shared expert) inside hyper-connections, and one layer with an n-gram embedding. Text only: no MTP block, no vision.
 *
 * Hyper-connections: the residual stream is hc (4) streams [B, T, hc, hidden], all equal to the embedding at the start. Before the attention and before the MLP a
 * mixer reads the streams: each stream is RMS-normed (a weight per stream and feature; the files hold 1 + w), a low rank network (down, silu, up) on all of them gives a
 * gate per stream and feature, and the layer's input is the mean over the streams of normed * sigmoid(gate); down also gives hc weights, 2 sigmoid(.), with which
 * the layer's output is added to each stream. After the last layer a mixer of the same kind (without the weights) is the output norm.
 *
 * The gated delta rule layer differs from Qwen3.5's by the gate of its norm (sigmoid, not silu) and the merged products (one for qkv and z, one for beta and alpha).
 *
 * The n-gram embedding (the layers of ple.layers; layer 1): per token, the hashes of its last n tokens (n = 2 .. ngram, an end-of-text token before the start of a text
 * and cutting everything older than itself) pick heads_per_ngram rows each of one large table; the rows are the layer's keys and values for a gated
 * addition to the streams, followed by a dilated depthwise causal convolution. The hash is graph operations on the tokens (Int64 products, xor, remainder); the table
 * is only looked up in. The last ngram - 1 tokens are the state ple.prev (stored as token - eos, so that a fresh state is the end-of-text token), the convolution's
 * history the state ple.conv.
 *
 * The sparse-attention indexer of the full attention layers is not computed: a text of at most top_k tokens (2048) selects every block, which is the dense attention
 * computed here (a text longer than that is a known gap, STATE.md of archs2).
 */
final class Qwen4Exp extends Qwen3_5
{
    private function hc(): int
    {
        return (int)$this->config['hc_count'];
    }

    private function ple(): ?array
    {
        return $this->config['ple'] ?? null;
    }

    protected function gdnInputs(Expression|Tensor $x, string $p, int|Expression $nb, int|Expression $t, int $hv, int $dv): array
    {
        if (!$this->weights->has($this->prefix . $p . 'in_proj_qkv_gate.weight')) return parent::gdnInputs($x, $p, $nb, $t, $hv, $dv);   // (Flash-Next: the products kept apart)
        $c = $this->config;
        $keyDim = (int)$c['linear_num_key_heads'] * (int)$c['linear_key_head_dim'];
        $qkv = 2 * $keyDim + $hv * $dv;
        $all = $this->linear($x, $p . 'in_proj_qkv_gate');          // [B, T, qkv + hv dv]
        $ba = $this->linear($x, $p . 'in_proj_ba');                 // [B, T, 2 hv]: beta, then alpha
        $last = fn($e, int $a, ?int $b) => new Slice($e, [[null, null], [null, null], [$a, $b]]);
        return [$last($all, 0, $qkv), new Reshape($last($all, $qkv, null), [$nb, $t, $hv, $dv]), new Reshape($last($ba, 0, $hv), [$nb, $t, $hv]), new Reshape($last($ba, $hv, null), [$nb, $t, $hv])];
    }

    protected function gdnGate(Expression $z): Expression
    {
        return new Sigmoid($z);
    }

    public function stateSpec(int $maxLen): array
    {
        $spec = parent::stateSpec($maxLen);
        if ($ple = $this->ple()) {
            $spec['ple.prev'] = [DType::Int64, [1, $ple['ngram'] - 1]];
            $spec['ple.conv'] = [$this->dtype, [1, ($ple['conv_kernel'] - 1) * $ple['ngram'], $this->hc() * $this->hiddenSize()]];
        }
        return $spec;
    }

    /** RMSNorm without a weight over the last axis, then the weight $w (broadcast: [hc, hidden] over [B, T, hc, hidden]) */
    private function streamNorm(Expression|Tensor $x, string $w): Expression
    {
        $h = $this->hiddenSize();
        $n = new RmsNorm($x, new Full([$h], 1.0, DType::Float32), (float)($this->config['rms_norm_eps'] ?? 1e-6));
        return $n * new Reshape($this->weights->converted($this->prefix . $w, $this->dtype), [1, 1, $this->hc(), $h]);
    }

    /**
     * The hyper-connection mixer of $p ("layers.N.hc_attn.", "layers.N.hc_ffn.", "hc_head." for the output). @return array{Expression, ?Expression} the mixed input [B, T, hidden]
     * and the weights of the output [B, T, hc] (2 sigmoid(inject): null for the output mixer)
     */
    private function hcMix(Expression $r, string $p, bool $inject): array
    {
        $hc = $this->hc();
        $h = $this->hiddenSize();
        $nb = $this->rows;
        $t = $r->shape[1];
        $xn = $this->streamNorm($r, $p . 'norm.weight');                             // [B, T, hc, H]
        $flat = new Reshape($xn, [$nb, $t, $hc * $h]);
        $r1 = (int)$this->config['hc_low_rank'];
        if ($inject && $this->weights->has($this->prefix . $p . 'down_inject.weight')) {
            $li = $this->linear($flat, $p . 'down_inject') * (1.0 / $hc);            // [B, T, r + hc]
            $lo = new Slice($li, [[null, null], [null, null], [0, $r1]]);
            $inj = new Slice($li, [[null, null], [null, null], [$r1, null]]);
        } elseif ($inject) {   // (Flash-Next: the down and inject products apart)
            $lo = $this->linear($flat, $p . 'down') * (1.0 / $hc);
            $inj = $this->linear($flat, $p . 'inject') * (1.0 / $hc);
        } else {
            $lo = $this->linear($flat, $p . 'down') * (1.0 / $hc);
            $inj = null;
        }
        $gate = new Reshape($this->linear(new Silu($lo), $p . 'up'), [$nb, $t, $hc, $h]);
        $mixed = new Sum($xn * new Sigmoid($gate), 2) * (1.0 / $hc);
        return [$mixed, $inj === null ? null : new Reshape(new Sigmoid($inj) * 2.0, [$nb, $t, $hc, 1])];
    }

    /** the rows of the n-gram table that every token's heads read: Int64 [B, T, heads], and the new ple.prev */
    private function pleIndices(Expression|Tensor $tokens, Expression|Tensor $prev, int|Expression $t): array
    {
        $ple = $this->ple();
        $nb = $this->rows;
        $n = $ple['ngram'];
        $eos = $ple['eos_token_id'];
        $per = $ple['heads_per_ngram'];
        // one sequence ($tokens [T]): everything on one axis, so that no operation of the graph is a bare reshape of an input; a pool of sequences ($tokens [B, T]): on the second axis
        $flat = !is_int($nb) ? false : $tokens->ndim === 1;
        $ax = $flat ? 0 : 1;
        $all = new Concat([($flat ? new Reshape($prev, [$n - 1]) : $prev) + $eos, $tokens], $ax);   // the tokens before the first, then the tokens
        $pos = new Arange(0, $t);
        $ctx = [$tokens];
        $cut = null;
        for ($s = 1; $s < $n; $s++) {   // the token s positions back; an end-of-text token among those closer (or itself, for s >= 2) cuts it and everything older: the end-of-text token instead
            $tok = new Take($all, $pos + ($n - 1 - $s), $ax);
            $ctx[] = $cut === null ? $tok : new Where($cut, new Full([], $eos, DType::Int64), $tok);
            $is = new Equal($tok, $eos);
            $cut = $cut === null ? $is : new \Skein\LogicalOr($cut, $is);
        }
        $rows = [];
        for ($g = 2; $g <= $n; $g++) {
            $mixed = null;
            for ($j = 0; $j < $g; $j++) {
                $m = new Mul($ctx[$j], new Full([], $ple['multipliers'][$j], DType::Int64));
                $mixed = $mixed === null ? $m : new BitwiseXor($mixed, $m);
            }
            $sl = array_slice($ple['head_vocab_sizes'], ($g - 2) * $per, $per);
            $of = array_slice($ple['head_offsets'], ($g - 2) * $per, $per);
            $rows[] = new Remainder(new Reshape($mixed, [$nb, $t, 1]), Tensor::fromArray($sl, DType::Int64)) + Tensor::fromArray($of, DType::Int64);   // [B, T, per]
        }
        $new = new Take($all, new Arange(0, $n - 1) + $t, $ax) - $eos;
        return [count($rows) > 1 ? new Concat($rows, 2) : $rows[0], $flat ? new Reshape($new, [1, $n - 1]) : $new];
    }

    /** the table rows of the tokens' heads, for the tests: [T][heads] */
    public function pleRows(array $ids): array
    {
        $ple = $this->ple();
        $this->rows = 1;
        [$idx] = $this->pleIndices(Tensor::fromArray($ids, DType::Int64), Tensor::fromArray([array_fill(0, $ple['ngram'] - 1, 0)], DType::Int64), count($ids));
        return (new \Skein\Project(backend: 'reference'))->compute(new Graph(['idx' => $idx]), [])[0]->jsonSerialize()[0];
    }

    /** the n-gram embedding rows (the table's rows of every token's heads): [B, T, hidden], and the new ple.prev */
    private function pleEmbedding(Expression $tokens, Expression $prev, int|Expression $t): array
    {
        $ple = $this->ple();
        $nb = $this->rows;
        [$idx, $new] = $this->pleIndices($tokens, $prev, $t);
        $name = $this->prefix . 'embed_tokens_per_layer.weight';
        $table = new Take($this->weights->converted($name, $this->dtype), $idx, 0);   // [B, T, heads, head_dim]: the rows converted as they are read (a lookup the front serves from the mapped file)
        $emb = new Reshape($table, [$nb, $t, (int)($ple['head_dim'] * count($ple['head_vocab_sizes']))]);
        return [$emb, $new];
    }

    /** the n-gram layer $l: the streams plus the gated value plus the convolution. @return array{Expression, array<string, Expression>} the streams and the new states */
    private function pleLayer(int $l, Expression $r, Expression $emb, array $state): array
    {
        $ple = $this->ple();
        $hc = $this->hc();
        $h = $this->hiddenSize();
        $nb = $this->rows;
        $t = $r->shape[1];
        $p = "layers.$l.ple.";
        $key = $this->streamNorm(new Reshape($this->linear($emb, $p . 'key'), [$nb, $t, $hc, $h]), $p . 'norm_key.weight');
        $value = new Reshape($this->linear($emb, $p . 'value'), [$nb, $t, 1, $h]);
        $query = $this->streamNorm($r, $p . 'norm_query.weight');
        $s = new Sum($key * $query, -1, true) * (1.0 / sqrt($h));                      // [B, T, hc, 1]
        $mag = new Sqrt(new Maximum(new Abs($s), 1e-6));
        $gate = new Sigmoid(new Where(new Less($s, 0.0), new Neg($mag), $mag));
        $gated = $value * $gate;                                                       // [B, T, hc, H]
        $norm = new Reshape($this->streamNorm($gated, $p . 'norm_conv.weight'), [$nb, $t, $hc * $h]);
        // a depthwise causal convolution, dilated by the n-gram size: out[t] = sum_k w[k] x[t - (K - 1 - k) dilation]; the history of the earlier calls first
        $k = $ple['conv_kernel'];
        $dil = $ple['ngram'];
        $hist = ($k - 1) * $dil;
        $padded = new Concat([$this->stateOf($state, 'ple.conv'), $norm], 1);          // [B, hist + T, hc H]
        $w = $this->weights->converted($this->prefix . $p . 'conv1d.weight', $this->dtype);   // [hc H, K]
        $pos = new Arange(0, $t);
        $conv = null;
        for ($i = 0; $i < $k; $i++) {
            $term = new Take($padded, $pos + $i * $dil, 1) * new Reshape(new Slice($w, [[null, null], [$i, $i + 1]]), [1, 1, $hc * $h]);
            $conv = $conv === null ? $term : $conv + $term;
        }
        $new = $this->writeState($state, 'ple.conv', new Take($padded, new Arange(0, $hist) + $t, 1));
        return [$r + $gated + new Reshape(new Silu($conv), [$nb, $t, $hc, $h]), ['ple.conv' => $new]];
    }

    public function decoder(int $maxLen, bool $embedInGraph = true, int $sampleK = 0, int $slots = 0): Graph
    {
        if ($this->recipe) return $this->recipeDecoder($maxLen, $embedInGraph, $sampleK, $slots, $this->stateDtype());
        if (!$embedInGraph) throw new \LogicException('Qwen4Exp: the n-gram embedding reads the token ids: embedInGraph must be true (images are not implemented)');
        try {
            return $this->build($maxLen, $sampleK, $slots);
        } finally {
            $this->rows = 1;
            $this->slotsIn = $this->positionsIn = null;
        }
    }

    public function forward(int $seqLen, int $batch = 0): Graph
    {
        throw new \LogicException('Qwen4Exp::forward(): training is not implemented');
    }

    private function build(int $maxLen, int $sampleK, int $slots): Graph
    {
        $position = $slots ? new Input('positions', DType::Int64, ['batch']) : new Input('position', DType::Int64, [1]);
        if ($slots) {
            $this->slotsIn = new Input('slots', DType::Int64, ['batch']);
            $this->positionsIn = $position;
        }
        $h = $this->hiddenSize();
        $hc = $this->hc();
        $token = new Input('tokens', DType::Int64, $slots ? ['batch', 'seq'] : ['seq']);
        if ($slots) {
            $this->rows = $token->shape[0];
            $t = $token->shape[1];
            $tokens = $token;
        } else {
            $t = $token->shape[0];
            $tokens = $token;
        }
        $nb = $this->rows;
        $x = new Reshape($this->embedding($token), [$nb, $t, $h]);
        $state = [];
        foreach ($this->stateSpec($maxLen) as $name => [$dt, $shape]) {
            if ($slots) $shape[0] = $slots;
            $state[$name] = new Input($name, $dt, $shape);
        }
        [$d, $rd, $theta] = $this->rope();
        $positions = $slots ? new Reshape(new Reshape($position, [$nb, 1]) + new Arange(0, $t), [$nb, 1, $t]) : new Reshape($position, [1]) + new Arange(0, $t);
        $out = [];
        $r = new Reshape(new \Skein\BroadcastTo(new Reshape($x, [$nb, $t, 1, $h]), [$nb, $t, $hc, $h]), [$nb, $t, $hc, $h]);   // hc equal streams
        $emb = null;
        if ($this->ple()) {
            [$emb, $prev] = $this->pleEmbedding($tokens, $this->stateOf($state, 'ple.prev'), $t);
            $out['out.ple.prev'] = $this->writeState($state, 'ple.prev', $prev);
        }
        foreach ($this->layerTypes() as $l => $type) {
            if ($emb !== null && in_array($l, $this->ple()['layers'], true)) {
                [$r, $new] = $this->pleLayer($l, $r, $emb, $state);
                foreach ($new as $name => $e) $out["out.$name"] = $e;
            }
            [$xa, $inj] = $this->hcMix($r, "layers.$l.hc_attn.", true);
            [$mix, $new] = $type === 'linear_attention' ? $this->linearAttention($l, $xa, $state, $t) : $this->fullAttention($l, $xa, $state, $positions, $position, $t);
            foreach ($new as $name => $e) $out["out.$name"] = $e;
            $r = $r + new Reshape($this->label($mix, $l, 'attn'), [$nb, $t, 1, $h]) * $inj;
            [$xf, $inj] = $this->hcMix($r, "layers.$l.hc_ffn.", true);
            $r = $this->label($r + new Reshape($this->label($this->mlp($xf, "layers.$l.mlp."), $l, 'mlp'), [$nb, $t, 1, $h]) * $inj, $l, 'out');
        }
        // the last token only: a sum with a one-hot row (a take of the last row is the whole of the input for one token: a stage of a placement that holds nothing else is an alias of its input, which the placement refuses)
        $r = new Sum($r * new Reshape(new Cast(new Equal(new Arange(0, $t), $t - 1), $this->dtype), [1, $t, 1, 1]), 1, true);
        [$x] = $this->hcMix($r, 'hc_head.', false);                                    // the output norm
        $headName = $this->weights->has('lm_head.weight') ? 'lm_head.weight' : $this->embeddingName();
        $logits = \Skein\tap($this->cast(new Reshape(new MatMul($this->act($x, $headName), new Permute($this->held($headName), [1, 0])), [$nb, $this->vocabSize()]), DType::Float32), 'logits');
        $extra = [];
        if ($sampleK > 0) {
            $extra = ['top.values' => $top = new Topk($logits, $sampleK, -1), 'top.indices' => $top->indices];
        }
        return $this->describe(new Graph(['logits' => $logits, 'next' => new Argmax($logits, -1)] + $extra + $out));
    }
}
