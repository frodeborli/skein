<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{DType, Tensor};
use Skein\{Abs, Arange, Argmax, Attention, BitwiseXor, Cast, Concat, Equal, Expression, FloorDivide, Full, Greater, Graph, Input, Less, LessEqual, LogicalNot, MatMul, Mul, Neg, Permute, Relu, Remainder, Reshape, RmsNorm, Rope, SetRows, Sigmoid, Silu, Slice, Sqrt, Sum, Take, Topk, Maximum, Where};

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
 * The sparse-attention indexer of the full attention layers (QSA): the keys of the indexer (a projection of the layer's input) are pooled in blocks of compress_ratio (4)
 * tokens (their mean, an RMS norm, a rotation to the position of the block's first token); a token scores each complete block before it by the sum over the indexer's
 * heads of relu(q . pooled) / sqrt(head dim) and attends to the top_k / ratio best blocks (2048 / 4 = 512) and the cells of its own incomplete block. A text of at most top_k
 * tokens selects every block, which is dense causal attention; the selection is only made (state ik.N, the raw indexer keys) when the generator's maxLen is above top_k and the model is the
 * single sequence form: the cells of the best blocks and of the tail are taken from the cache (Take, per token) and attended to with an Attention over them, a batch of tokens
 * a batch of rows (a long chunk needs memory in proportion to its length times top_k: the generator's chunk is what the placement says fits, Generator::sizing()).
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
        $c = $this->config;
        foreach ($this->layerTypes() as $l => $type) {   // the raw keys of the indexer, a row per position (the cache's length rounded up to whole blocks)
            if ($type !== 'linear_attention' && $maxLen > (int)$c['indexer_top_k'] && ($r = (int)($c['compress_ratios'][$l] ?? 0)) > 0 && $this->cacheLayout === 'positions') {
                $spec["ik.$l"] = [$this->dtype, [1, intdiv($maxLen + $r - 1, $r) * $r, (int)$c['indexer_head_dim']]];
            }
        }
        if ($ple = $this->ple()) {
            $spec['ple.prev'] = [DType::Int64, [1, $ple['ngram'] - 1]];
            $spec['ple.conv'] = [$this->dtype, [1, ($ple['conv_kernel'] - 1) * $ple['ngram'], $this->hc() * $this->hiddenSize()]];
        }
        return $spec;
    }

    /** the attention of a full layer over the cache: dense causal (AttentionKv) or, with the state ik.N, over the blocks the indexer selects (see the class) */
    protected function cachedAttention(int $l, Expression|Tensor $x, Expression $q, Expression $k, Expression $v, array $state, string $ck, $positions, $position, int $h, int $hk, int|Expression $t): array
    {
        if (!isset($state["ik.$l"]) || $this->slotsIn !== null || is_array($positions)) return parent::cachedAttention($l, $x, $q, $k, $v, $state, $ck, $positions, $position, $h, $hk, $t);
        $c = $this->config;
        $p = "layers.$l.self_attn.";
        [$d, $rd, $theta] = $this->rope();
        $dim = (int)$c['indexer_head_dim'];
        $ih = (int)$c['indexer_heads'];
        $r = (int)$c['compress_ratios'][$l];
        $ik = $state["ik.$l"];
        $sp = (int)$ik->shape[1];
        $nbk = intdiv($sp, $r);
        $s = (int)$state["k.$ck"]->shape[1];
        $irope = min($rd, $dim);
        // the raw keys of the indexer, written at the positions of the tokens; the blocks' pooled keys over all of them (a block not yet complete is never selected)
        $raw = $this->linear($x, $p . 'indexer.k_proj');                                                    // [1, T, dim]
        $ikNew = new SetRows(new Reshape($ik, [$sp, $dim]), $positions, new Reshape($raw, [$t, $dim]));
        $pooled = $this->norm(new Sum(new Reshape($ikNew, [$nbk, $r, $dim]), 1) * (1.0 / $r), $p . 'indexer.k_norm.weight');
        $pooled = new Rope($pooled, new Arange(0, $nbk) * $r, $theta, $irope);                              // [nbk, dim], rotated to its first token
        $qi = $this->norm(new Reshape($this->linear($x, $p . 'indexer.q_proj'), [$t, $ih, $dim]), $p . 'indexer.q_norm.weight');
        $qi = new Rope($qi, new Reshape($positions, [$t, 1]), $theta, $irope);
        $score = new Sum(new Relu(new MatMul($qi, new Permute($pooled, [1, 0]))), 1) * (1.0 / sqrt($dim));   // [T, nbk]
        $pos = new Reshape($positions, [$t, 1]);
        $visible = new LessEqual(new Reshape(new Arange(0, $nbk) * $r + ($r - 1), [1, $nbk]), $pos);        // a block from its last token on
        $score = new Where($visible, $score, -1e30);
        $kb = min($nbk, intdiv((int)$c['indexer_top_k'], $r));
        $top = new Topk($score, $kb, -1);                                                                    // the kb best blocks of each token (ties: the lower block)
        $live = new Greater($top->values, -1e29);                                                            // (an invisible block fills in where fewer than kb are visible)
        $cells = new Reshape(new Reshape($top->indices, [$t, $kb, 1]) * $r + new Reshape(new Arange(0, $r), [1, 1, $r]), [$t, $kb * $r]);
        $liveCells = new Reshape(new \Skein\BroadcastTo(new Reshape($live, [$t, $kb, 1]), [$t, $kb, $r]), [$t, $kb * $r]);
        $tail = new FloorDivide($pos + 1, $r) * $r + new Reshape(new Arange(0, $r - 1), [1, $r - 1]);       // the cells of the token's own incomplete block
        $cells = new Concat([$cells, $tail], 1);                                                             // [T, N]: the cells each token attends to
        $alive = new Concat([$liveCells, new Less($tail, $pos + 1)], 1);
        $cells = new Where($alive, $cells, 0);
        $n = $kb * $r + $r - 1;
        $kc = new SetRows(new Reshape($state["k.$ck"], [$s, $hk * $d]), $positions, new Reshape($this->toCache($k), [$t, $hk * $d]));
        $vc = new SetRows(new Reshape($state["v.$ck"], [$s, $hk * $d]), $positions, new Reshape($this->toCache($v), [$t, $hk * $d]));
        $rows = fn(Expression $e) => new Permute(new Reshape(new Take($e, $cells, 0), [$t, $n, $hk, $d]), [0, 2, 1, 3]);   // [T, hk, N, d]: a token's rows are its batch
        $conv = fn(Expression $e) => $this->cacheDtype === $this->dtype ? $e : new Cast($e, $this->dtype);
        $a = new Attention(new Permute(new Reshape($q, [$t, 1, $h, $d]), [0, 2, 1, 3]), $conv($rows($kc)), $conv($rows($vc)), new Reshape(new LogicalNot($alive), [$t, 1, 1, $n]));
        $kvShape = [1, $s, $hk, $d];
        $kc = new Reshape($kc, $kvShape);
        $vc = new Reshape($vc, $kvShape);
        $this->indexerState["ik.$l"] = new Reshape($ikNew, [1, $sp, $dim]);
        return [new Reshape($a, [1, $t, $h * $d]), $kc, $vc];
    }

    /** the new indexer states of the layers built so far (build() adds them to the graph's outputs) */
    private array $indexerState = [];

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

    /** (compiler 4, item 1+4) the flat token batch: each token's sequence and its index in it ([N] each), and each sequence's length ([R]) */
    private ?array $flatIdx = null;
    private function flatIndex(int|Expression $t): array
    {
        if ($this->flatIdx !== null) return $this->flatIdx;
        $R = $this->flatRows;
        $i = new Arange(0, $t);
        $ends = new Slice($this->startsIn, [[1, null]]);
        $seq = new Sum(new Cast(new LessEqual(new Reshape($ends, [1, $R]), new Reshape($i, [$t, 1])), DType::Int64), 1);   // (the sequences that end at or before it)
        $rel = $i - new Take($this->startsIn, $seq, 0);
        $len = $ends - new Slice($this->startsIn, [[0, $R]]);
        return $this->flatIdx = [$i, $seq, $rel, $len];
    }
    /**
     * (compiler 4, item 1+4) the flat token batch's history: the rows of concat(state [R * H, ...], new [N, ...]) that a token reads $b back in its own sequence
     * (from its state where the sequence's tokens do not reach), [N]; and with $b null, each sequence's new state, its last H rows, [R, H]
     */
    private function flatHistory(int $H, ?int $b, int|Expression $t): Expression
    {
        [$i, $seq, $rel, $len] = $this->flatIndex($t);
        $R = $this->flatRows;
        if ($b !== null) return new Where(new \Skein\GreaterEqual($rel, $b), $i - $b + $R * $H, $seq * $H + ($H - $b) + $rel);
        $j = new Reshape(new Arange(0, $H), [1, $H]);
        $l = new Reshape($len, [$R, 1]);
        $r = $l - $H + $j;   // (the row's index in its sequence's tokens; below 0: its state's row H + r)
        $start = new Reshape(new Slice($this->startsIn, [[0, $R]]), [$R, 1]);
        return new Where(new \Skein\GreaterEqual($r, 0), $start + $r + $R * $H, new Reshape(new Arange(0, $R) * $H, [$R, 1]) + $H + $r);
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
        $fr = $this->flatRows;   // (compiler 4, item 1+4: the flat token batch, each token's history in its own sequence)
        $all = $fr ? new Concat([new Reshape($prev + $eos, [$fr * ($n - 1)]), new Reshape($tokens, [$t])], 0)
            : new Concat([($flat ? new Reshape($prev, [$n - 1]) : $prev) + $eos, $tokens], $ax);   // the tokens before the first, then the tokens
        $pos = new Arange(0, $t);
        $ctx = [$tokens];
        $cut = null;
        for ($s = 1; $s < $n; $s++) {   // the token s positions back; an end-of-text token among those closer (or itself, for s >= 2) cuts it and everything older: the end-of-text token instead
            $tok = $fr ? new Reshape(new Take($all, $this->flatHistory($n - 1, $s, $t), 0), [1, $t]) : new Take($all, $pos + ($n - 1 - $s), $ax);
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
        if ($fr) $new = new Take($all, $this->flatHistory($n - 1, null, $t), 0) - $eos;   // [R, n - 1]
        elseif ($this->validIn === null) $new = new Take($all, new Arange(0, $n - 1) + $t, $ax) - $eos;
        elseif ($flat) $new = new Take($all, new Arange(0, $n - 1) + new Reshape($this->validIn, [1]), 0) - $eos;   // (the last n-1 tokens up to the last valid one)
        else $new = new Reshape($this->takeFrom($all, $this->validIn, $n - 1, $nb, []), [$nb, $n - 1]) - $eos;
        return [count($rows) > 1 ? new Concat($rows, 2) : $rows[0], $flat && !$fr ? new Reshape($new, [1, $n - 1]) : $new];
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
        $fr = $this->flatRows;   // (compiler 4, item 1+4: the flat token batch, the rows of each token's own sequence)
        $padded = $fr ? new Concat([new Reshape($this->stateOf($state, 'ple.conv'), [$fr * $hist, $hc * $h]), new Reshape($norm, [$t, $hc * $h])], 0)
            : new Concat([$this->stateOf($state, 'ple.conv'), $norm], 1);          // [B, hist + T, hc H]
        $w = $this->weights->converted($this->prefix . $p . 'conv1d.weight', $this->dtype);   // [hc H, K]
        $pos = new Arange(0, $t);
        $conv = null;
        for ($i = 0; $i < $k; $i++) {
            $rowsOf = $fr ? new Reshape(new Take($padded, $this->flatHistory($hist, ($k - 1 - $i) * $dil, $t), 0), [1, $t, $hc * $h]) : new Take($padded, $pos + $i * $dil, 1);
            $term = $rowsOf * new Reshape(new Slice($w, [[null, null], [$i, $i + 1]]), [1, 1, $hc * $h]);
            $conv = $conv === null ? $term : $conv + $term;
        }
        if ($fr) {
            $new = $this->writeState($state, 'ple.conv', new Take($padded, $this->flatHistory($hist, null, $t), 0));   // [R, hist, hc H]
            return [$r + $gated + new Reshape(new Silu($conv), [$nb, $t, $hc, $h]), ['ple.conv' => $new]];
        }
        $last = $this->validIn === null ? new Take($padded, new Arange(0, $hist) + $t, 1) : $this->takeFrom($padded, $this->validIn, $hist, $nb, [$hc * $h]);   // (the last hist inputs up to the last valid token)
        $new = $this->writeState($state, 'ple.conv', $last);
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

    // (compiler round 4, item 0) padded() is Qwen3_5's (the gated delta rule and its convolution); here the n-gram states are the last tokens and
    // inputs up to the last valid token (ple.prev, ple.conv), the logits the last valid token's; the indexer's raw keys of a padded token are written
    // past the valid ones (a block is selected only from its last token on: only once real tokens wrote over them)

    public function forward(int $seqLen, int $batch = 0): Graph
    {
        throw new \LogicException('Qwen4Exp::forward(): training is not implemented');
    }

    /** (compiler 4, item 1+4) the flat token batch's decoder: as Qwen3_5::flatDecoder(); the n-gram states read each token's history in its own sequence */
    public function flatDecoder(int $maxLen, int $rows, int $pool, int $sampleK = 0): Graph
    {
        if ($this->recipe) return $this->recipeFlatDecoder($maxLen, $rows, $pool, $sampleK, $this->stateDtype());   // (the recipe's flat step)
        if ($this->validIn !== null) throw new \LogicException('flatDecoder(): not for a padded decoder');
        $this->flatRows = $rows;
        try {
            return $this->build($maxLen, $sampleK, $pool);
        } finally {
            $this->rows = 1;
            $this->flatRows = 0;
            $this->flatIdx = null;
            $this->slotsIn = $this->positionsIn = $this->startsIn = null;
        }
    }

    private function build(int $maxLen, int $sampleK, int $slots): Graph
    {
        $fr = $this->flatRows;
        $position = $slots ? new Input('positions', DType::Int64, [$fr ?: 'batch']) : new Input('position', DType::Int64, [1]);
        if ($slots) {
            $this->slotsIn = new Input('slots', DType::Int64, [$fr ?: 'batch']);
            $this->positionsIn = $position;
        }
        $h = $this->hiddenSize();
        $hc = $this->hc();
        $token = new Input('tokens', DType::Int64, $fr ? [1, 'tokens'] : ($slots ? ['batch', 'seq'] : ['seq']));
        if ($fr) {   // (the flat token batch: one row of every sequence's tokens)
            $this->startsIn = new Input('starts', DType::Int64, [$fr + 1]);
            $this->rows = 1;
            $t = $token->shape[1];
            $tokens = $token;
        } elseif ($slots) {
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
        $positions = $fr ? new Reshape(new Input('tpos', DType::Int64, [1, 'tokens']), [1, 1, $t])   // (each token's own position)
            : ($slots ? new Reshape(new Reshape($position, [$nb, 1]) + new Arange(0, $t), [$nb, 1, $t]) : new Reshape($position, [1]) + new Arange(0, $t));
        $out = [];
        $this->indexerState = [];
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
        foreach ($this->indexerState as $name => $e) $out["out.$name"] = $e;
        if ($this->slotsIn !== null) {   // (the batch form does not select: the indexer's states are there, written back as they are, so that every state has its output)
            foreach ($state as $name => $st) if (str_starts_with($name, 'ik.')) $out["out.$name"] = new SetRows($st, $this->slotsIn, new Take($st, $this->slotsIn, 0));
        }
        // the last token only: a sum with a one-hot row (a take of the last row is the whole of the input for one token: a stage of a placement that holds nothing else is an alias of its input, which the placement refuses)
        if ($fr) {   // each sequence's last token (vLLM's logits_indices): [R, 1, hc, hidden]
            $r = new Reshape(new Take(new Reshape($r, [$t, $hc, $h]), new Input('last', DType::Int64, [$fr]), 0), [$fr, 1, $hc, $h]);
            $this->rows = $nb = $fr;
        } else {
        $last = $this->validIn === null ? new Reshape(new Cast(new Equal(new Arange(0, $t), $t - 1), $this->dtype), [1, $t, 1, 1])
            : new Reshape(new Cast(new Equal(new Reshape(new Arange(0, $t), [1, $t]), new Reshape($this->validIn - 1, [$nb, 1])), $this->dtype), [$nb, $t, 1, 1]);   // (the last valid token's row)
        $r = new Sum($r * $last, 1, true);
        }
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
