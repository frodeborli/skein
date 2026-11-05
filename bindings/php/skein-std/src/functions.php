<?php
/**
 * Composites: neural network building blocks written in the primitives of libskein. Every one of them is an ordinary function of Tensors and Expressions that returns an
 * Expression, so it composes with everything else and runs on every backend (the reference backend, onnxruntime, iree). See docs/feature-ledger.md for why each is a composite and
 * not a primitive, and which of them a backend may replace by a fused kernel.
 *
 * Shapes follow the NumPy / PyTorch conventions: "axis" is an int (negative counts from the end), reductions keep the dimension with $keepdims.
 */

namespace Skein;

use Buffers\{Buffer, DType, Tensor};

/** the elements of a reduction: the product of the sizes of $axes (all axes if null), as an int when the shapes are known, else as a 0-d Int64 Expression */
function reduced_count(Tensor|Expression $x, int|array|null $axis): int|Expression
{
    $nd = $x->ndim;
    $axes = $axis === null ? range(0, $nd - 1) : (array)$axis;
    $n = 1;
    foreach ($axes as $a) {
        $d = $x->shape[$a < 0 ? $a + $nd : $a];
        $n = $n * $d;
    }
    return $n;
}

/** the mean over $axis (null: all axes) */
function mean(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false): Expression
{
    return sum($x, $axis, $keepdims) / reduced_count($x, $axis);
}

/** the absolute value (of a float or signed integer tensor) */
function abs(Tensor|Expression $x): Expression
{
    return maximum($x, neg($x));
}

function minimum(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b): Expression
{
    return neg(maximum(neg($a), neg($b)));
}

/** the minimum along $axis */
function min(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false): Expression
{
    return neg(max(neg($x), $axis, $keepdims));
}

/** 1 / sqrt(x) */
function rsqrt(Tensor|Expression $x): Expression
{
    return reciprocal(sqrt($x));
}

/** log(1 + x), accurate for small x as long as x + 1 is: the primitives have no log1p */
function log1p(Tensor|Expression $x): Expression
{
    return log($x + 1.0);
}

/**
 * Root mean square normalisation over the last axis. The statistics are computed in $compute (Float32: the half precision types lose the variance).
 *
 * $offset: the weight is applied as (1 + w) (Gemma, Qwen3.5) instead of w (Llama).
 * $castBeforeScale: Llama rounds the normalised value to the input dtype before it is multiplied by the weight; Qwen3.5 multiplies in Float32 and rounds once. With the default
 * (false) the result is rounded to the dtype of $x at the end, which is what both models call "the dtype of the input".
 */
function rms_norm(Tensor|Expression $x, Tensor|Expression|null $weight, float $eps = 1e-6, bool $offset = false, bool $castBeforeScale = false, DType $compute = DType::Float32): Expression
{
    // a named composite ("rms_norm"): onnxruntime runs it as one SimplifiedLayerNormalization (Float32 statistics, as below) instead of about nine kernels; other backends run the decomposition
    if ($compute === DType::Float32 && $x->dtype !== null && !getenv('SKEIN_NO_FUSED_NORM')) {
        $shape = array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray());
        return composite('rms_norm', $weight === null ? [$x] : [$x, $weight], ['eps' => $eps, 'offset' => (int)$offset, 'cast_before_scale' => (int)$castBeforeScale],
            [[$x->dtype, $shape]], fn(array $o, array $a) => [rms_norm_decomposed($o[0], $o[1] ?? null, $a['eps'], (bool)$a['offset'], (bool)$a['cast_before_scale'])], ['onnxruntime'])[0];
    }
    return rms_norm_decomposed($x, $weight, $eps, $offset, $castBeforeScale, $compute);
}

/**
 * rms_norm($x + $residual, ...) and the sum itself (the residual stream of a transformer: the sum feeds the next layer, its norm this one), the sum in
 * the dtype of $x. A named composite ("add_rms_norm"): one kernel of the onnxruntime plugin; the decomposition elsewhere. @return array{Expression, Expression}
 */
function add_rms_norm(Tensor|Expression $x, Tensor|Expression $residual, Tensor|Expression $weight, float $eps = 1e-6, bool $offset = false): array
{
    $decompose = fn(array $o, array $a) => [rms_norm_decomposed($o[0] + $o[1], $o[2], $a['eps'], (bool)$a['offset']), $o[0] + $o[1]];
    if (getenv('SKEIN_NO_FUSED_NORM') || $x->dtype === null) {
        return $decompose([$x, $residual, $weight], ['eps' => $eps, 'offset' => (int)$offset]);
    }
    $shape = array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray());
    return composite('add_rms_norm', [$x, $residual, $weight], ['eps' => $eps, 'offset' => (int)$offset], [[$x->dtype, $shape], [$x->dtype, $shape]], $decompose, ['onnxruntime']);
}

/** the decomposition of rms_norm() */
function rms_norm_decomposed(Tensor|Expression $x, Tensor|Expression|null $weight, float $eps = 1e-6, bool $offset = false, bool $castBeforeScale = false, DType $compute = DType::Float32): Expression
{
    $in = $x->dtype;
    $h = $in === $compute ? $x : cast($x, $compute);
    $h = $h * rsqrt(mean($h * $h, -1, true) + $eps);
    if ($castBeforeScale && $in !== null && $in !== $compute) {
        $h = cast($h, $in);
    }
    if ($weight !== null) {
        $w = $weight->dtype === $h->dtype ? $weight : cast($weight, $h->dtype ?? $compute);
        $h = $h * ($offset ? $w + 1.0 : $w);
    }
    return $in !== null && $h->dtype !== $in ? cast($h, $in) : $h;
}

/** layer normalisation over the last axis (statistics in $compute) */
function layer_norm(Tensor|Expression $x, Tensor|Expression|null $weight, Tensor|Expression|null $bias = null, float $eps = 1e-5, DType $compute = DType::Float32): Expression
{
    $in = $x->dtype;
    $h = $in === $compute ? $x : cast($x, $compute);
    $c = $h - mean($h, -1, true);
    $h = $c * rsqrt(mean($c * $c, -1, true) + $eps);
    if ($weight !== null) {
        $h = $h * cast($weight, $compute);
    }
    if ($bias !== null) {
        $h = $h + cast($bias, $compute);
    }
    return $in !== null && $h->dtype !== $in ? cast($h, $in) : $h;
}

/** x * sigmoid(x) (swish) */
function silu(Tensor|Expression $x): Expression
{
    return $x * sigmoid($x);
}

/** the Gaussian error linear unit; $approximate: the tanh form (gelu_pytorch_tanh, gelu_new) */
function gelu(Tensor|Expression $x, bool $approximate = false): Expression
{
    if ($approximate) {
        return 0.5 * $x * (1.0 + tanh(0.7978845608028654 * ($x + 0.044715 * $x * $x * $x)));
    }
    return 0.5 * $x * (1.0 + erf($x * 0.7071067811865476));
}

/** log(1 + exp(x)), stable for large |x| (the same value as torch's softplus with threshold 20 to float32 precision) */
function softplus(Tensor|Expression $x): Expression
{
    return maximum($x, 0.0) + log(1.0 + exp(neg(abs($x))));
}

/** x / sqrt(sum(x^2) + eps) along $axis (the form of the FLA library: eps inside the root) */
function l2_normalize(Tensor|Expression $x, int $axis = -1, float $eps = 1e-6): Expression
{
    return $x * rsqrt(sum($x * $x, $axis, true) + $eps);
}

/** softmax along $axis, computed in $compute (default Float32) and returned in the dtype of $x */
function softmax(Tensor|Expression $x, int $axis = -1, ?DType $compute = DType::Float32): Expression
{
    $in = $x->dtype;
    $h = $compute !== null && $in !== $compute ? cast($x, $compute) : $x;
    $e = exp($h - max($h, $axis, true));
    $p = $e / sum($e, $axis, true);
    return $in !== null && $p->dtype !== $in ? cast($p, $in) : $p;
}

function log_softmax(Tensor|Expression $x, int $axis = -1): Expression
{
    $s = $x - max($x, $axis, true);
    return $s - log(sum(exp($s), $axis, true));
}

/** index of the first maximum along $axis, as Int64 (what torch.argmax returns): vocab - 1 - (the last index of the maximum in the flipped axis) */
function argmax(Tensor|Expression $x, int $axis = -1): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $n = $x->shape[$ax];
    $shape = array_fill(0, $nd, 1);
    $shape[$ax] = $n;
    $idx = reshape(arange(0, $n, 1, DType::Int32), $shape);   // Int32: a 64-bit integer max is not available everywhere (onnxruntime), and no vocabulary has 2^31 entries
    $hit = equal($x, max($x, $ax, true));
    return cast(min(where($hit, $idx, $n), $ax), DType::Int64);
}

/** repeats every slice along $axis $times times in a row (numpy.repeat / torch.repeat_interleave): [a, b] with times 2 -> [a, a, b, b] */
function repeat_interleave(Tensor|Expression $x, int $times, int $axis): Expression
{
    if ($times === 1) {
        return $x;
    }
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $shape = $x->shape->toArray();
    $before = array_slice($shape, 0, $ax + 1);
    $after = array_slice($shape, $ax + 1);
    $expanded = reshape($x, [...$before, 1, ...$after]);
    $target = [...$before, $times, ...$after];
    $joined = array_slice($shape, 0, $ax);
    $joined[] = $shape[$ax] * $times;
    return reshape(broadcast_to($expanded, $target), [...$joined, ...$after]);
}

/** the position of every element along $axis as an integer tensor broadcastable against a tensor of $ndim axes of which $axis has $n elements */
function iota(int $ndim, int $axis, int $n, DType $dtype = DType::Int64): Expression
{
    $shape = array_fill(0, $ndim, 1);
    $shape[$axis] = $n;
    return reshape(arange(0, $n, 1, $dtype), $shape);
}

/** an upper-left to lower-right triangle of ones: 1 where column <= row + $diagonal (a causal mask of $n by $m) */
function tril_mask(int $n, int $m, int $diagonal = 0): Expression
{
    return less(iota(2, 1, $m), iota(2, 0, $n) + ($diagonal + 1));
}

/** inverse frequencies of rotary embeddings: theta^(-2i/dim), i = 0 .. dim/2 - 1, as a Float32 Tensor of dim/2 elements (computed in float64 and rounded, as transformers does) */
function rope_inv_freq(int $dim, float $theta = 10000.0): Tensor
{
    $f = [];
    for ($i = 0; $i < $dim; $i += 2) {
        $f[] = 1.0 / ($theta ** ($i / $dim));
    }
    return Buffer::fromString(pack('g*', ...$f), false)->view(DType::Float32, [count($f)]);
}

/**
 * cos and sin tables of rotary embeddings in the "rotate half" layout: for integer $positions of shape [...] the Float32 tables of shape [..., dim] (the frequencies twice).
 * $invFreq: rope_inv_freq(). The angles are computed in Float32, as transformers does, whatever the dtype of the model.
 *
 * @return array{Expression, Expression}
 */
function rope_cos_sin(Tensor|Expression $positions, Tensor|Expression $invFreq): array
{
    $angles = reshape(cast($positions, DType::Float32), [...$positions->shape->toArray(), 1]) * $invFreq;
    $emb = concat([$angles, $angles], -1);
    return [cos($emb), sin($emb)];
}

/** [-x2, x1] where x1, x2 are the halves of the last axis */
function rotate_half(Tensor|Expression $x): Expression
{
    $d = $x->shape[$x->ndim - 1];
    $h = intdiv($d, 2);
    $nd = $x->ndim;
    $all = array_fill(0, $nd - 1, [null, null]);
    return concat([neg(slice($x, [...$all, [$h, null]])), slice($x, [...$all, [0, $h]])], -1);
}

/**
 * Rotary position embedding of the first $rotaryDim features of the last axis of $x (all of them if null: partial rotary embeddings leave the rest alone). $cos and $sin: the tables of
 * rope_cos_sin(), broadcastable against $x and of $rotaryDim features. Computed in the dtype of the tables (Float32), the result has the dtype of $x.
 */
function apply_rope(Tensor|Expression $x, Tensor|Expression $cos, Tensor|Expression $sin, ?int $rotaryDim = null): Expression
{
    $nd = $x->ndim;
    $d = $x->shape[$nd - 1];
    $rd = $rotaryDim ?? $d;
    $all = array_fill(0, $nd - 1, [null, null]);
    $in = $x->dtype;
    $xr = $rd === $d ? $x : slice($x, [...$all, [0, $rd]]);
    $xr = $in !== null && $in !== $cos->dtype ? cast($xr, $cos->dtype) : $xr;
    $r = $xr * $cos + rotate_half($xr) * $sin;
    if ($in !== null && $in !== $r->dtype) {
        $r = cast($r, $in);
    }
    return $rd === $d ? $r : concat([$r, slice($x, [...$all, [$rd, null]])], -1);
}

/**
 * Attention with grouped key/value heads (GQA; with Hk = Hq it is plain multi-head attention): a named composite ("attention_gqa"). The decomposition, which every backend runs, is written in
 * primitives: the key and value heads are not repeated, the query heads of a group are a batch dimension of the matrix product. A backend may recognise the name and attributes and run a fused
 * kernel (none does yet: see the feature ledger).
 *
 * @param Tensor|Expression $q [B, Hq, Tq, D]
 * @param Tensor|Expression $k [B, Hk, S, D]
 * @param Tensor|Expression $v [B, Hk, S, Dv]
 * @param Tensor|Expression|null $mask Bool, true where a query may attend: [Tq, S] or [B, 1, Tq, S] (the same for every head), or null for none
 * @param float|null $scale default 1 / sqrt(D)
 * @return Expression [B, Hq, Tq, Dv], in the dtype of $q; the scores and the softmax are Float32
 */
function attention(Tensor|Expression $q, Tensor|Expression $k, Tensor|Expression $v, Tensor|Expression|null $mask = null, ?float $scale = null, DType $compute = DType::Float32): Expression
{
    $dims = $q->shape->toArray();
    $d = $dims[3];
    $out = array_map(fn($x) => is_int($x) ? $x : null, [$dims[0], $dims[1], $dims[2], $v->shape[3]]);
    return composite('attention_gqa', $mask === null ? [$q, $k, $v] : [$q, $k, $v, $mask], ['scale' => $scale ?? 1.0 / \sqrt($d), 'compute' => $compute->name, 'mask' => $mask !== null],
        [[$q->dtype ?? DType::Float32, $out]], 'Skein\\attention_decomposed')[0];
}

/** the decomposition of attention() */
function attention_decomposed(array $ops, array $attrs): array
{
    [$q, $k, $v] = $ops;
    $mask = $ops[3] ?? null;
    $compute = constant(DType::class . '::' . $attrs['compute']);
    [$b, $hq, $tq, $d] = $q->shape->toArray();
    $hk = $k->shape[1];
    $s = $k->shape[2];
    $dv = $v->shape[3];
    $g = intdiv($hq, $hk);
    $in = $q->dtype;
    $q5 = reshape($q, [$b, $hk, $g, $tq, $d]);
    $k5 = permute_dims(reshape($k, [$b, $hk, 1, $s, $d]), [0, 1, 2, 4, 3]);
    $scores = cast(matmul($q5, $k5), $compute) * $attrs['scale'];
    if ($mask !== null) {
        $m = $mask->ndim === 2 ? reshape($mask, [1, 1, 1, $tq, $s]) : reshape($mask, [$b, 1, 1, $tq, $s]);
        $scores = where($m, $scores, -INF);
    }
    $p = softmax($scores, -1, null);
    if ($in !== null && $in !== $compute) {
        $p = cast($p, $in);
    }
    return [reshape(matmul($p, reshape($v, [$b, $hk, 1, $s, $dv])), [$b, $hq, $tq, $dv])];
}

/**
 * One layer's attention over a key/value cache, the cache write included: a named composite ("attention_kv"). The new keys and values are written into the caches at
 * $position .. $position + T - 1, and the queries attend to every cached position up to their own (causal). Returns the attention output and the two updated caches.
 *
 * The decomposition writes with update_slice (a static-shape update at a device-side position: the same graph for every position). A backend that has a fused kernel runs the whole
 * thing as one operator that updates the caches in place when each output cache is written over the input cache it comes from (onnxruntime: com.microsoft.GroupQueryAttention with
 * one shared past/present buffer: FlashAttention on CUDA, work proportional to the position instead of to the length of the cache).
 *
 * @param Tensor|Expression $q [B, T, Hq * D] (rotary position embedding already applied)  @param Tensor|Expression $k [B, T, Hk * D]  @param Tensor|Expression $v [B, T, Hk * D]
 * @param Tensor|Expression $kCache [B, Hk, MAX, D]  @param Tensor|Expression $vCache [B, Hk, MAX, D]  @param Tensor|Expression $position Int64 [1]: where the first new token goes
 * @return array{Expression, Expression, Expression} the output [B, T, Hq * D], the key cache and the value cache
 */
function attention_kv(Tensor|Expression $q, Tensor|Expression $k, Tensor|Expression $v, Tensor|Expression $kCache, Tensor|Expression $vCache, Tensor|Expression $position, int $heads, int $kvHeads, ?float $scale = null, bool $fused = true): array
{
    [$b, $t, $hd] = array_map(fn($x) => is_int($x) ? $x : null, $q->shape->toArray());
    $d = intdiv($hd, $heads);
    $dt = $q->dtype ?? DType::Float32;
    $cacheOut = [$kCache->dtype ?? $dt, array_map(fn($x) => is_int($x) ? $x : null, $kCache->shape->toArray())];
    return composite('attention_kv', [$q, $k, $v, $kCache, $vCache, $position], ['heads' => $heads, 'kv_heads' => $kvHeads, 'scale' => $scale ?? 1.0 / \sqrt($d), 'tokens' => $t],
        [[$dt, [$b, $t, $hd]], $cacheOut, [$vCache->dtype ?? $dt, array_map(fn($x) => is_int($x) ? $x : null, $vCache->shape->toArray())]], 'Skein\\attention_kv_decomposed', $fused && !getenv('SKEIN_NO_FUSED_ATTENTION') ? ['onnxruntime'] : []);
}

/** the decomposition of attention_kv() */
function attention_kv_decomposed(array $ops, array $attrs): array
{
    [$q, $k, $v, $kc, $vc, $pos] = $ops;
    [$b, $t] = $q->shape->toArray();
    $h = $attrs['heads'];
    $hk = $attrs['kv_heads'];
    $d = intdiv($q->shape[2], $h);
    $max = $kc->shape[2];
    $q4 = permute_dims(reshape($q, [$b, $t, $h, $d]), [0, 2, 1, 3]);
    $k4 = permute_dims(reshape($k, [$b, $t, $hk, $d]), [0, 2, 1, 3]);
    $v4 = permute_dims(reshape($v, [$b, $t, $hk, $d]), [0, 2, 1, 3]);
    $p = reshape($pos, []);
    $kc2 = update_slice($kc, $k4, [0, 0, $p, 0]);
    $vc2 = update_slice($vc, $v4, [0, 0, $p, 0]);
    $mask = less(iota(2, 1, $max), reshape($pos, [1, 1]) + iota(2, 0, $t) + 1);                    // [T, MAX]: key m is visible to the token at position p + i when m <= p + i
    $o = attention($q4, $kc2, $vc2, $mask, $attrs['scale']);
    return [reshape(permute_dims($o, [0, 2, 1, 3]), [$b, $t, $h * $d]), $kc2, $vc2];
}

/** a cache [B, H, MAX, D] with $new [B, H, 1, D] written at $position (an Int64 tensor of one element, or a 0-d one): a static-shape update, the same graph for every position */
function cache_set(Tensor|Expression $cache, Tensor|Expression $new, Tensor|Expression $position, int $axis = 2): Expression
{
    $n = $cache->shape[$axis];
    return where(equal(iota($cache->ndim, $axis, $n), reshape($position, [])), $new, $cache);
}

/**
 * The gated delta rule (Qwen3.5 / Qwen3-Next linear attention, Gated DeltaNet) for ONE token: the recurrent form. All in Float32.
 *   S' = S * exp(g);  d = (v - sum_k(S' * k)) * beta;  S'' = S' + k (x) d;  o = sum_k(S'' * q)
 * q and k are l2-normalised (eps 1e-6 inside the root) and q is scaled by 1/sqrt(dk), as the FLA kernels do ($l2 = false: the caller has done it).
 *
 * @param Tensor|Expression $q [B, H, dk]  @param Tensor|Expression $k [B, H, dk]  @param Tensor|Expression $v [B, H, dv]
 * @param Tensor|Expression $g [B, H] (the log of the decay)  @param Tensor|Expression $beta [B, H]  @param Tensor|Expression $state [B, H, dk, dv]
 * @return array{Expression, Expression} the output [B, H, dv] and the new state
 */
function gated_delta_rule_step(Tensor|Expression $q, Tensor|Expression $k, Tensor|Expression $v, Tensor|Expression $g, Tensor|Expression $beta, Tensor|Expression $state, bool $l2 = true): array
{
    [$b, $h, $dk] = $q->shape->toArray();
    $dv = $v->shape[2];
    if ($l2) {
        $q = l2_normalize(cast($q, DType::Float32), -1, 1e-6) * (1.0 / \sqrt($dk));
        $k = l2_normalize(cast($k, DType::Float32), -1, 1e-6);
    }
    $s = $state * reshape(exp(cast($g, DType::Float32)), [$b, $h, 1, 1]);
    $kv = reshape($k, [$b, $h, $dk, 1]);
    $mem = sum($s * $kv, 2);
    $delta = (cast($v, DType::Float32) - $mem) * reshape(cast($beta, DType::Float32), [$b, $h, 1]);
    $s = $s + $kv * reshape($delta, [$b, $h, 1, $dv]);
    return [sum($s * reshape($q, [$b, $h, $dk, 1]), 2), $s];
}

/**
 * One decode step of a gated delta rule layer with the gated RMSNorm of its output, as in Qwen3.5 / Qwen3-Next: q, k [B, Hk, dk] with Hk key heads
 * (repeated to the Hv value heads), v and z [B, Hv, dv], g and beta [B, Hv], the state [B, Hv, dk, dv] Float32, the norm weight [dv] (applied as w,
 * not 1 + w). Returns [y [B, Hv, dv] in the dtype of q: rms_norm(o, w, eps) * silu(z), the new state].
 *
 * A named composite ("gated_delta_rule_step"): onnxruntime runs it as one kernel of the plugin (skein.GatedDeltaRuleStep: CUDA, or C on the CPU) in
 * place of about forty small kernels per layer; other backends run the decomposition (gated_delta_rule_step(), rms_norm(), silu()).
 */
function gated_delta_rule_decode(Tensor|Expression $q, Tensor|Expression $k, Tensor|Expression $v, Tensor|Expression $g, Tensor|Expression $beta, Tensor|Expression $state,
    Tensor|Expression $normWeight, Tensor|Expression $z, float $eps = 1e-6, bool $l2 = true, ?array $rawGates = null): array
{
    [$b, $hk, $dk] = $q->shape->toArray();
    $hv = $v->shape[1];
    $dv = $v->shape[2];
    $decompose = function (array $o, array $a) use ($hk, $hv, $dk) {
        [$q, $k, $v, $g, $beta, $state, $w, $z] = $o;
        if (count($o) === 10) {   /* raw gates: g = -exp(A_log) * softplus(a + dt_bias), beta = sigmoid(b) in the dtype of b, as Float32 */
            [$ga, $gb, $aLog, $dtBias] = [$g, $beta, $o[8], $o[9]];
            $beta = cast(sigmoid($gb), DType::Float32);
            $g = neg(exp(cast($aLog, DType::Float32))) * softplus(cast($ga, DType::Float32) + cast($dtBias, DType::Float32));
        }
        $rep = intdiv($hv, $hk);
        if ($rep > 1) {
            $q = repeat_interleave($q, $rep, 1);
            $k = repeat_interleave($k, $rep, 1);
        }
        [$out, $s] = gated_delta_rule_step($q, $k, $v, $g, $beta, $state, (bool)$a['l2']);
        $y = rms_norm($out, $w, $a['eps']) * silu(cast($z, DType::Float32));
        return [cast($y, $o[0]->dtype), $s];
    };
    $ops = [$q, $k, $v, $g, $beta, $state, $normWeight, $z];
    if ($rawGates !== null) {   // g and beta are a and b; the gates are computed with A_log and dt_bias (one kernel on onnxruntime)
        $ops = [$q, $k, $v, $rawGates['a'], $rawGates['b'], $state, $normWeight, $z, $rawGates['A_log'], $rawGates['dt_bias']];
    }
    if (getenv('SKEIN_NO_FUSED_DELTA_RULE')) {
        return $decompose($ops, ['l2' => (int)$l2, 'eps' => $eps]);
    }
    return composite('gated_delta_rule_step', $ops, ['scale' => 1.0 / \sqrt($dk), 'eps' => $eps, 'l2' => (int)$l2, 'gated' => 1],
        [[$q->dtype, [$b, $hv, $dv]], [DType::Float32, [$b, $hv, $dk, $dv]]], $decompose, ['onnxruntime']);
}

/**
 * The decode step of a short causal convolution (Mamba, gated DeltaNet): x [B, C] the new input, the state [B, C, K-1] the K-1 inputs before it,
 * the taps w [C, K]; returns [y [B, C] = silu(sum_j window_j * w_j) (no silu with $silu false), the new state], in the dtype of x (each product and
 * partial sum in that dtype). A named composite ("causal_conv1d_update"): one kernel of the onnxruntime plugin; the decomposition elsewhere.
 */
function causal_conv1d_update(Tensor|Expression $x, Tensor|Expression $state, Tensor|Expression $w, bool $silu = true): array
{
    [$b, $c] = $x->shape->toArray();
    $kk = $w->shape[1];
    $decompose = function (array $o, array $a) use ($b, $c, $kk) {
        [$x, $state, $w] = $o;
        $window = concat([$state, reshape($x, [$b, $c, 1])], 2);                         // [B, C, K]
        $acc = null;
        for ($j = 0; $j < $kk; $j++) {
            $term = reshape(slice($window, [[null, null], [null, null], [$j, $j + 1]]), [$b, $c]) * reshape(slice($w, [[null, null], [$j, $j + 1]]), [1, $c]);
            $acc = $acc === null ? $term : $acc + $term;
        }
        return [$a['silu'] ? silu($acc) : $acc, slice($window, [[null, null], [null, null], [1, $kk]])];
    };
    if (getenv('SKEIN_NO_FUSED_CONV')) {
        return $decompose([$x, $state, $w], ['silu' => (int)$silu]);
    }
    return composite('causal_conv1d_update', [$x, $state, $w], ['silu' => (int)$silu], [[$x->dtype, [$b, $c]], [$x->dtype, [$b, $c, $kk - 1]]], $decompose, ['onnxruntime']);
}

/**
 * The same for T tokens at once, in the chunked form of the FLA kernels (one chunk of T tokens, T <= 64 is the sensible range): the decays of the chunk are a cumulative sum (a matrix product
 * with a triangular matrix of ones), the dependence of each token on the earlier ones of the chunk is the inverse of a unit lower-triangular matrix (its Neumann series, ceil(log2 T)
 * squarings: the matrix is nilpotent), and the state is updated once for the chunk. Only matmul, elementwise operations and reductions: no loop, no scan.
 *
 * @param Tensor|Expression $q [B, T, H, dk]  @param Tensor|Expression $k [B, T, H, dk]  @param Tensor|Expression $v [B, T, H, dv]
 * @param Tensor|Expression $g [B, T, H]  @param Tensor|Expression $beta [B, T, H]  @param Tensor|Expression $state [B, H, dk, dv]
 * @return array{Expression, Expression} the outputs [B, T, H, dv] and the new state
 */
function gated_delta_rule_chunk(Tensor|Expression $q, Tensor|Expression $k, Tensor|Expression $v, Tensor|Expression $g, Tensor|Expression $beta, Tensor|Expression $state, bool $l2 = true): array
{
    [$b, $t, $h, $dk] = $q->shape->toArray();
    $dv = $v->shape[3];
    $f = DType::Float32;
    $q = cast($q, $f);
    $k = cast($k, $f);
    if ($l2) {
        $q = l2_normalize($q, -1, 1e-6);
        $k = l2_normalize($k, -1, 1e-6);
    }
    $to = fn($x) => permute_dims(cast($x, $f), [0, 2, 1, 3]);                 // [B, H, T, *]
    $q = $to($q) * (1.0 / \sqrt($dk));
    $k = $to($k);
    $v = $to($v);
    $g = permute_dims(cast($g, $f), [0, 2, 1]);                               // [B, H, T]
    $beta = permute_dims(cast($beta, $f), [0, 2, 1]);
    $vb = $v * reshape($beta, [$b, $h, $t, 1]);
    $kb = $k * reshape($beta, [$b, $h, $t, 1]);
    $upper = reshape(cast(less(iota(2, 0, $t), iota(2, 1, $t) + 1), $f), [1, 1, $t, $t]);   // U[j, i] = 1 for j <= i
    $gc = reshape(matmul(reshape($g, [$b, $h, 1, $t]), $upper), [$b, $h, $t]);   // cumulative sum over the chunk: [B, H, T]
    $lower = tril_mask($t, $t);                                                // j <= i
    $strict = tril_mask($t, $t, -1);                                           // j < i
    $diff = reshape($gc, [$b, $h, $t, 1]) - reshape($gc, [$b, $h, 1, $t]);
    $decay = exp(where($lower, $diff, -INF));                                  // exp(gc_i - gc_j) for j <= i, else 0
    $nil = neg(where($strict, matmul($kb, permute_dims($k, [0, 1, 3, 2])) * $decay, 0.0));   // strictly lower triangular
    $eye = cast(equal(iota(2, 0, $t), iota(2, 1, $t)), $f);
    $m = $eye + $nil;                                                          // (I - N)^-1 = I + N + N^2 + ... = (I + N)(I + N^2)(I + N^4)...
    $p = $nil;
    for ($e = 2; $e < $t; $e *= 2) {
        $p = matmul($p, $p);
        $m = matmul($m, $eye + $p);
    }
    $value = matmul($m, $vb);
    $kCumdecay = matmul($m, $kb * reshape(exp($gc), [$b, $h, $t, 1]));
    $attn = matmul($q, permute_dims($k, [0, 1, 3, 2])) * $decay;
    $vNew = $value - matmul($kCumdecay, $state);
    $out = matmul($q * reshape(exp($gc), [$b, $h, $t, 1]), $state) + matmul($attn, $vNew);
    $last = slice($gc, [[null, null], [null, null], [-1, null]]);               // [B, H, 1]
    $s = $state * reshape(exp($last), [$b, $h, 1, 1])
        + matmul(permute_dims($k * reshape(exp($last - $gc), [$b, $h, $t, 1]), [0, 1, 3, 2]), $vNew);
    return [permute_dims($out, [0, 2, 1, 3]), $s];
}

/** a cache [B, H, MAX, D] with $new [B, H, T, D] written at the positions $positions (Int64 [T], distinct, inside the cache): T tokens at once, as a product with a one-hot matrix */
function cache_set_chunk(Tensor|Expression $cache, Tensor|Expression $new, Tensor|Expression $positions, int $axis = 2): Expression
{
    $max = $cache->shape[$axis];
    $t = $new->shape[$axis];
    $dt = $cache->dtype ?? DType::Float32;
    $onehot = cast(equal(reshape(iota(1, 0, $max), [1, $max]), reshape($positions, [$t, 1])), $dt);      // [T, MAX]
    $covered = reshape(sum($onehot, 0), [1, 1, $max, 1]);
    return $cache * (1.0 - $covered) + matmul(reshape(permute_dims($onehot, [1, 0]), [1, 1, $max, $t]), $new);
}
