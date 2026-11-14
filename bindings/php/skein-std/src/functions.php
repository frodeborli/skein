<?php
/**
 * Building blocks written in the primitives and the named operations of libskein (rms_norm, softmax, attention, gated_delta_rule ... are functions of the
 * extension: operations with a decomposition that a backend may run as a kernel). Every one of them is an ordinary function of Tensors and Expressions that
 * returns an Expression, so it composes with everything else and runs on every backend. See docs/feature-ledger.md for why each is what it is.
 *
 * Shapes follow the NumPy / PyTorch conventions: "axis" is an int (negative counts from the end), reductions keep the dimension with $keepdims.
 */

namespace Skein;

use Buffers\{Buffer, DType, Tensor};

/** the elements of a reduction: the product of the sizes of $axes (all axes if null), as an int when the shapes are known, else as a 0-d Int64 Expression */
function reduced_count(Tensor|Expression $x, int|array|null $axis): int|Expression
{
    $nd = $x->ndim;
    $axes = $axis === null ? ($nd ? range(0, $nd - 1) : []) : (array)$axis;   // (range(0, -1) is [0, -1])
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
    $n = fn($v) => is_int($v) || is_float($v) ? -$v : neg($v);   /* (a PHP number stays one: neg() of it would be a Float64 value, not a weak one) */
    return neg(maximum($n($a), $n($b)));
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
 * rms_norm($x + $residual, ...) and the sum itself (the residual stream of a transformer: the sum feeds the next layer, its norm this one), the sum in
 * the dtype of $x. Not an operation: a backend may fuse the add into the norm (ggml-cuda fuses it). @return array{Expression, Expression}
 */
function add_rms_norm(Tensor|Expression $x, Tensor|Expression $residual, Tensor|Expression $weight, float $eps = 1e-6, bool $offset = false): array
{
    $sum = $x + $residual;
    return [rms_norm($sum, $weight, $eps, $offset), $sum];
}

/** x / sqrt(sum(x^2) + eps) along $axis (the form of the FLA library: eps inside the root) */
function l2_normalize(Tensor|Expression $x, int $axis = -1, float $eps = 1e-6): Expression
{
    return $x * rsqrt(sum($x * $x, $axis, true) + $eps);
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
    $idx = reshape(arange(0, $n, 1, DType::Int32), $shape);   // Int32: a 64-bit integer max is not available everywhere, and no vocabulary has 2^31 entries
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

/**
 * Seeds the library's generator (Skein\train\Rng::default(), torch.manual_seed's equivalent): the layers made after it without an Rng of their own
 * get the same starting weights for the same seed, and Dropout the same masks. Returns the generator.
 */
function seed(int $seed): train\Rng
{
    $rng = train\Rng::default();
    [$rng->seed, $rng->offset, $rng->blocksPerStep] = [$seed, 0, 0];   // (a fresh generator: the graphs made after it count their numbers from 0)
    return $rng;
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
function rope_cos_sin(Tensor|Expression $positions, Tensor|Expression $invFreq, bool $interleaved = false): array
{
    $p = reshape(cast($positions, DType::Float32), [...$positions->shape->toArray(), 1]);
    /* [f0, f0, f1, f1 ...] for rope(..., interleaved: true): the frequencies repeated, then the products (the same values as the products repeated,
     * without a value of one more dimension than the positions have) */
    $emb = $interleaved ? $p * repeat_interleave($invFreq, 2, -1) : concat([$p * $invFreq, $p * $invFreq], -1);
    return [cos($emb), sin($emb)];
}

/** a cache [B, H, MAX, D] with $new [B, H, 1, D] written at $position (an Int64 tensor of one element, or a 0-d one): a static-shape update, the same graph for every position */
function cache_set(Tensor|Expression $cache, Tensor|Expression $new, Tensor|Expression $position, int $axis = 2): Expression
{
    $n = $cache->shape[$axis];
    return where(equal(iota($cache->ndim, $axis, $n), reshape($position, [])), $new, $cache);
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

/**
 * A loop over the leading axis of stacked tensors, as one operation (JAX's lax.scan): $body(array $carry, callable $row) returns
 * [array $nextCarry, array $values]; $row($stacked) gives the iteration's row of a [$length, ...] tensor (the stacked weights of a layer).
 * Returns [array $finalCarry, array $stackedValues] (each value [$length, ...], row i from iteration i). The meaning is the unrolled loop;
 * the pjrt backend runs one stablehlo.while, so the body compiles once. grad() of it is a reverse scan; $checkpoint: activation checkpointing
 * (grad() keeps only the carries of each iteration and computes the rest again).
 */
function scan(callable $body, array $init, int $length, bool $reverse = false, bool $checkpoint = false): array
{
    static $serial = 0;
    $id = $serial++;
    $carry = [];
    foreach ($init as $k => $v) $carry[$k] = new Input("scan$id.c" . count($carry), $v->dtype, $v->shape->toArray());
    $rows = []; $xs = [];
    $row = function (Tensor|Expression $stacked) use (&$rows, &$xs, $id, $length): Input {
        $key = spl_object_id($stacked);
        if (!isset($rows[$key])) {
            $shape = $stacked->shape->toArray();
            if (($shape[0] ?? null) !== $length) throw new \ValueError("scan(): a stacked tensor of [$length, ...] expected, [" . implode(', ', $shape) . '] given');
            $rows[$key] = new Input("scan$id.x" . count($rows), $stacked->dtype, array_slice($shape, 1));
            $xs[$key] = $stacked;
        }
        return $rows[$key];
    };
    [$next, $values] = $body($carry, $row);
    if (array_keys($next) !== array_keys($carry)) throw new \ValueError('scan(): the body must return the carries under the keys of $init');
    $r = scan_loop([...array_values($next), ...array_values($values)], array_values($carry), array_values($rows), array_values($init), array_values($xs), $length, $reverse, $checkpoint);
    return [array_combine(array_keys($carry), array_slice($r, 0, count($carry))), $values ? array_combine(array_keys($values), array_slice($r, count($carry))) : []];
}

/**
 * Activation checkpointing of a part of a model: $f(array $values): array, the values it returns under the keys of $values, each of the same
 * shape and dtype (a layer: the residual stream in and out). grad() keeps only $values for the backward pass and computes what $f makes from
 * them again there: less memory (a layer's inner values are not kept), about one more forward pass of work. A scan of one iteration.
 */
function checkpoint(callable $f, array $values): array
{
    [$c] = scan(fn(array $c, callable $row) => [$f($c), []], $values, 1, false, true);
    return $c;
}

/** Inputs standing for the values of $like (Tensors or Expressions of known shape), under the same keys */
function stand_ins(string $prefix, array $like): array
{
    $r = [];
    foreach ($like as $k => $v) $r[$k] = new Input($prefix . count($r), $v->dtype, $v->shape->toArray());
    return $r;
}

/**
 * A loop while a predicate holds, as one operation (JAX's lax.while_loop): $cond(array $carry) returns a 0-d Bool, $body(array $carry) the next
 * carries under the keys of $init (same dtypes and shapes). Returns the final carries. The callables may read any value from outside (inputs,
 * tensors, expressions of them). $maxIterations: the loop also stops after that many iterations, and grad() of it works (the iterations run
 * backwards over the carries the loop keeps per iteration: $maxIterations x their size of memory, only when the gradient is computed); null:
 * unbounded, no gradient. The pjrt backend compiles it (stablehlo.while); elsewhere libskein drives the loop, reading the predicate after each
 * iteration (one small read per iteration; on ggml each iteration is one run of a compiled plan).
 */
function while_loop(callable $cond, callable $body, array $init, ?int $maxIterations = null): array
{
    static $serial = 0;
    $carry = stand_ins('while' . $serial++ . '.c', $init);
    $next = $body($carry);
    if (array_keys($next) !== array_keys($carry)) throw new \ValueError('while_loop(): the body must return the carries under the keys of $init');
    $r = while_loop_op($cond($carry), array_values($next), array_values($carry), array_values($init), $maxIterations ?? -1);
    return array_combine(array_keys($carry), $r);
}

/**
 * One of two branches, as one operation (JAX's lax.cond): $pred a 0-d Bool; $true(array $operands) and $false(array $operands) return values
 * of the same dtypes and shapes (one Expression, or an array of them under the same keys). Only the chosen branch runs. The branches may also
 * read values from outside directly; $operands just names them. grad() of it is the gradient of the branch taken.
 */
function cond(Tensor|Expression $pred, callable $true, callable $false, array $operands = []): Expression|array
{
    static $serial = 0;
    $params = stand_ins('cond' . $serial++ . '.p', $operands);
    $t = $true($params);
    $f = $false($params);
    $one = !is_array($t);
    $t = $one ? [$t] : $t;
    $f = $one ? [$f] : $f;
    if (array_keys($t) !== array_keys($f)) throw new \ValueError('cond(): both branches must return the same keys');
    $r = cond_op($pred, array_values($t), array_values($f), array_values($params), array_values($operands));
    return $one ? $r[0] : array_combine(array_keys($t), $r);
}

/** $x with no gradient through it (JAX's lax.stop_gradient, torch's detach()): custom_vjp() with an empty backward function */
function stop_gradient(Tensor|Expression $x): Expression
{
    return custom_vjp(fn(array $a) => $a['x'] + 0, fn() => [], ['x' => $x]);
}

/**
 * A function with a gradient of its own (JAX's custom_vjp, torch.autograd.Function): $f(array $args) returns an Expression or an array of them;
 * $bwd(array $args, $outputs, $cotangents) returns the gradients of the arguments under their keys (a key left out, or null: none), where
 * $outputs and $cotangents have the shape of $f's result. Returns $f($args); grad() uses $bwd instead of differentiating $f. Values $f reads
 * from outside get no gradient through it (pass them in $args).
 */
function custom_vjp(callable $f, callable $bwd, array $args): Expression|array
{
    static $serial = 0, $depth = 0;
    /* (the gradient is traced here, at once: a $bwd that calls the function it differentiates recursed until memory ran out; a depth no
     * real nesting reaches turns that into an error) */
    if ($depth >= 32) throw new \LogicException('custom_vjp(): nested 32 deep; does the gradient function call the function it is the gradient of?');
    $id = $serial++;
    $params = stand_ins("vjp$id.p", $args);
    $depth++;
    try {
        $out = $f($params);
        $one = !is_array($out);
        $outs = $one ? [$out] : $out;
        $cot = [];
        foreach ($outs as $k => $o) $cot[$k] = new Input("vjp$id.ct" . count($cot), $o->dtype, $o->shape->toArray());
        $g = $bwd($params, $out, $one ? reset($cot) : $cot);
    } finally {
        $depth--;
    }
    $grads = [];
    foreach ($params as $k => $p) $grads[] = $g[$k] ?? null;
    $r = custom_vjp_op(array_values($outs), array_values($params), array_values($cot), $grads, array_values($args));
    return $one ? $r[0] : array_combine(array_keys($outs), $r);
}


/**
 * Uniform random numbers in [$lo, $hi) of $shape from Philox bits (Skein\philox: $seed, the counter $offset in blocks of 4 words): the top 24 bits of
 * each word over 2^24 (Float32's resolution), then scaled. Uses random_blocks($shape) counter blocks from $offset.
 */
function random_uniform(Tensor|Expression|int $seed, Tensor|Expression|int $offset, array $shape, float $lo = 0.0, float $hi = 1.0, DType $dtype = DType::Float32): Expression
{
    $u = cast(bitwise_right_shift(philox($seed, $offset, $shape), cast(8, DType::UInt32)), DType::Float32) * (1.0 / 16777216.0);
    $u = $lo == 0.0 && $hi == 1.0 ? $u : $u * ($hi - $lo) + $lo;
    return cast($u, $dtype);
}

/** normal random numbers (Box-Muller over two uniforms per value: sqrt(-2 ln(1 - u1)) cos(2 pi u2)); uses random_blocks($shape, 2) blocks */
function random_normal(Tensor|Expression|int $seed, Tensor|Expression|int $offset, array $shape, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32): Expression
{
    $n = (int)array_product($shape);
    $u = random_uniform($seed, $offset, [2, $n]);
    $u1 = reshape(slice($u, [[0, 1]]), $shape);
    $u2 = reshape(slice($u, [[1, 2]]), $shape);
    $z = sqrt(-2.0 * log(1.0 - $u1)) * cos($u2 * (2.0 * M_PI));
    return cast($std == 1.0 && $mean == 0.0 ? $z : $z * $std + $mean, $dtype);
}

/** the counter blocks (4 words each) that $values values per element of $shape take from the offset */
function random_blocks(array $shape, int $values = 1): int
{
    return intdiv((int)array_product($shape) * $values + 3, 4);
}

/* ---- activations not among the named operations (gelu, silu, sigmoid, tanh, softplus, softmax are) ---- */

/** max(x, 0): torch's relu */
function relu(Tensor|Expression $x): Expression
{
    return maximum($x, 0.0);
}

/** x where x > 0, $slope x elsewhere: torch's leaky_relu */
function leaky_relu(Tensor|Expression $x, float $slope = 0.01): Expression
{
    return where(less(0.0, $x), $x, $x * $slope);
}

/** x where x > 0, $alpha (exp(x) - 1) elsewhere: torch's elu */
function elu(Tensor|Expression $x, float $alpha = 1.0): Expression
{
    return where(less(0.0, $x), $x, (exp(minimum($x, 0.0)) - 1.0) * $alpha);
}

/* ---- comparisons, logic, rounding (NumPy / PyTorch names): compositions of less, equal, bitwise operations on Bool and floor_divide ---- */

function greater(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b): Expression
{
    return less($b, $a);
}

/** a <= b (false where either is NaN) */
function less_equal(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b): Expression
{
    return bitwise_or(less($a, $b), equal($a, $b));
}

function greater_equal(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b): Expression
{
    return less_equal($b, $a);
}

/** a != b (true where either is NaN) */
function not_equal(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b): Expression
{
    return logical_not(equal($a, $b));
}

/** the logical operations: any dtype, nonzero is true; Bool results */
function logical_not(Tensor|Expression $x): Expression
{
    return equal(cast($x, DType::Bool), false);
}

function logical_and(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return bitwise_and(cast($a, DType::Bool), cast($b, DType::Bool));
}

function logical_or(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return bitwise_or(cast($a, DType::Bool), cast($b, DType::Bool));
}

function isnan(Tensor|Expression $x): Expression
{
    return not_equal($x, $x);
}

function isinf(Tensor|Expression $x): Expression
{
    return equal(abs($x), INF);
}

/** neither NaN nor infinite (x - x is 0 exactly then) */
function isfinite(Tensor|Expression $x): Expression
{
    return equal($x - $x, 0);
}

/** whether any (all) of the elements along $axis are nonzero; an empty reduction is false (true) as in NumPy */
function any(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false): Expression
{
    return less(0, sum(cast(cast($x, DType::Bool), DType::Int32), $axis, $keepdims));
}

function all(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false): Expression
{
    return equal(sum(cast(logical_not($x), DType::Int32), $axis, $keepdims), 0);
}

/** rounding of floats (integers are returned as they are); the gradient is zero, as in PyTorch */
function floor(Tensor|Expression $x): Expression
{
    return $x->dtype->isFloatingPoint() ? floor_divide($x, 1) : $x + 0;
}

function ceil(Tensor|Expression $x): Expression
{
    return $x->dtype->isFloatingPoint() ? neg(floor(neg($x))) : $x + 0;
}

/** towards zero */
function trunc(Tensor|Expression $x): Expression
{
    return $x->dtype->isFloatingPoint() ? where(less($x, 0), ceil($x), floor($x)) : $x + 0;
}

/** to the nearest integer, halves to the even one (numpy.round, torch.round) */
function round(Tensor|Expression $x): Expression
{
    if (!$x->dtype->isFloatingPoint()) return $x + 0;
    $f = floor($x);
    $d = $x - $f;
    $up = logical_or(less(0.5, $d), logical_and(equal($d, 0.5), equal(remainder($f, 2), 1)));
    return where($up, $f + 1, $f);
}

/** -1, 0 or 1 (NaN stays NaN) */
function sign(Tensor|Expression $x): Expression
{
    $s = cast(less(0, $x), $x->dtype) - cast(less($x, 0), $x->dtype);
    return $x->dtype->isFloatingPoint() ? where(isnan($x), $x, $s) : $s;
}

/** $x limited to [$min, $max] (either may be null); the gradient passes where $min <= x <= $max, as in PyTorch away from the bounds */
function clamp(Tensor|Expression $x, Tensor|Expression|int|float|null $min = null, Tensor|Expression|int|float|null $max = null): Expression
{
    if ($min !== null) $x = maximum($x, $min);
    return $max !== null ? minimum($x, $max) : $x + 0;
}

/* ---- reductions ---- */

/** index of the first minimum along $axis, as Int64 (torch.argmin) */
function argmin(Tensor|Expression $x, int $axis = -1): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $n = $x->shape[$ax];
    $hit = equal($x, min($x, $ax, true));
    return cast(min(where($hit, iota($nd, $ax, $n, DType::Int32), $n), $ax), DType::Int64);
}

/** the variance along $axis: the mean squared deviation, divided by n - $correction (NumPy's ddof: 0, the default of NumPy and JAX; torch.var's default is 1) */
function variance(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false, int $correction = 0): Expression
{
    $d = $x - mean($x, $axis, true);
    return sum($d * $d, $axis, $keepdims) / (reduced_count($x, $axis) - $correction);
}

/** the standard deviation: sqrt(variance()) */
function std(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false, int $correction = 0): Expression
{
    return sqrt(variance($x, $axis, $keepdims, $correction));
}

/** log(sum(exp(x))) along $axis without overflow: the maximum taken out first (a slice of -inf stays -inf) */
function logsumexp(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false): Expression
{
    $m = max($x, $axis, true);
    $m = where(equal($m, -INF), 0, $m);
    $r = log(sum(exp($x - $m), $axis, $keepdims));
    return $r + ($keepdims ? $m : reshape($m, $r->shape->toArray()));
}

/** vector norms along $axis (null: all axes): $ord 2 (Euclidean), 1, INF, -INF, or any other p > 0 */
function norm(Tensor|Expression $x, float $ord = 2, int|array|null $axis = null, bool $keepdims = false): Expression
{
    return match (true) {
        $ord == 2 => sqrt(sum($x * $x, $axis, $keepdims)),
        $ord == 1 => sum(abs($x), $axis, $keepdims),
        $ord == INF => max(abs($x), $axis, $keepdims),
        $ord == -INF => min(abs($x), $axis, $keepdims),
        $ord > 0 => pow(sum(pow(abs($x), $ord), $axis, $keepdims), 1 / $ord),
        default => throw new \ValueError("norm(): no norm of order $ord"),
    };
}

/* ---- cumulative operations: log2(n) steps of x op (x shifted by 1, 2, 4 ... along the axis); the gradients follow from the steps ---- */

function scan_shifted(callable $op, Tensor|Expression $x, int $axis): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $n = $x->shape[$ax];
    if (!is_int($n)) throw new \ValueError('a cumulative operation needs the length of its axis');
    for ($k = 1; $k < $n; $k *= 2) {
        $r = array_fill(0, $nd, [null, null]);
        $r[$ax] = [0, $n - $k];
        $w = array_fill(0, $nd, [0, 0]);
        $w[$ax] = [$k, 0];
        $x = where(less(iota($nd, $ax, $n, DType::Int32), $k), $x, $op($x, pad(slice($x, $r), $w, 0)));
    }
    return $x + 0;
}

function cumsum(Tensor|Expression $x, int $axis = 0): Expression
{
    return scan_shifted(fn($a, $b) => $a + $b, $x, $axis);
}

function cumprod(Tensor|Expression $x, int $axis = 0): Expression
{
    return scan_shifted(fn($a, $b) => $a * $b, $x, $axis);
}

function cummax(Tensor|Expression $x, int $axis = 0): Expression
{
    return scan_shifted(fn($a, $b) => maximum($a, $b), $x, $axis);
}

function cummin(Tensor|Expression $x, int $axis = 0): Expression
{
    return scan_shifted(fn($a, $b) => minimum($a, $b), $x, $axis);
}

/* ---- sorting and indexing ---- */

/** the values sorted along $axis and their indices (Int64): topk() of the whole axis, so equal values keep their order (a stable sort) @return array{Expression, Expression} */
function sort(Tensor|Expression $x, int $axis = -1, bool $descending = false): array
{
    $n = $x->shape[$axis < 0 ? $axis + $x->ndim : $axis];
    return topk($x, $n, $axis, $descending);
}

function argsort(Tensor|Expression $x, int $axis = -1, bool $descending = false): Expression
{
    return sort($x, $axis, $descending)[1];
}

/**
 * the elements of $x at $indices along $axis (numpy.take_along_axis, torch.gather): $indices has the rank of $x, the other axes broadcast against
 * those of $x; negative indices count from the end. One take() from the flattened $x (its gradient: a scatter_add)
 */
function take_along_axis(Tensor|Expression $x, Tensor|Expression $indices, int $axis): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $xs = $x->shape->toArray();
    if ($indices->ndim !== $nd) throw new \ValueError("take_along_axis(): the indices have {$indices->ndim} axes, x $nd");
    $is = $xs;
    $is[$ax] = $indices->shape[$ax];
    $i = broadcast_to(cast($indices, DType::Int64), $is);
    $i = where(less($i, 0), $i + $xs[$ax], $i);
    $lin = null;
    $stride = 1;
    for ($a = $nd - 1; $a >= 0; $a--) {
        $t = ($a === $ax ? $i : iota($nd, $a, $is[$a])) * $stride;
        $lin = $lin === null ? $t : $lin + $t;
        $stride *= $xs[$a];
    }
    return take(reshape($x, [$stride]), $lin, 0);
}

/** $x with the elements below (tril: above) the $diagonal-th diagonal of the last two axes set to zero (numpy.triu / numpy.tril) */
function triu(Tensor|Expression $x, int $diagonal = 0): Expression
{
    [$n, $m] = array_slice($x->shape->toArray(), -2);
    return where(tril_mask($n, $m, $diagonal - 1), 0, $x);
}

function tril(Tensor|Expression $x, int $diagonal = 0): Expression
{
    [$n, $m] = array_slice($x->shape->toArray(), -2);
    return where(tril_mask($n, $m, $diagonal), $x, 0);
}

/** one-hot vectors of $n classes on a new last axis (torch.nn.functional.one_hot; jax.nn.one_hot gives Float32): an index outside [0, n) gives zeros */
function one_hot(Tensor|Expression $indices, int $n, DType $dtype = DType::Int64): Expression
{
    return cast(equal(reshape($indices, [...$indices->shape->toArray(), 1]), arange(0, $n, 1, $indices->dtype)), $dtype);
}

/**
 * Einstein summation (numpy.einsum, torch.einsum) of one or more operands: "ij,jk->ik", "bhqd,bhkd->bhqk", "...ij,...jk->...ik", "ii->i" (a label
 * twice in one operand: its diagonal), "ii" (the trace). "..." stands for the leading axes an operand's labels do not name (right-aligned across
 * operands; size-1 axes broadcast, as in numpy). Without "->" the output is "..." and then the labels that occur once, in alphabetical order. Each
 * pair is a batched matmul (permute_dims, reshape, matmul), operands from left to right; a label of one operand that is not in the output is summed
 * first, a diagonal is a product with the identity and a sum.
 */
function einsum(string $spec, Tensor|Expression ...$operands): Expression
{
    $spec = str_replace(' ', '', $spec);
    [$ins, $out] = str_contains($spec, '->') ? explode('->', $spec, 2) : [$spec, null];
    $ins = explode(',', $ins);
    if (count($ins) !== count($operands)) throw new \ValueError('einsum(): ' . count($ins) . ' operand specs, ' . count($operands) . ' operands');
    foreach ([...$ins, $out ?? ''] as $l) if (!preg_match('/^[a-zA-Z]*(\.\.\.)?[a-zA-Z]*$/', $l)) throw new \ValueError("einsum(): '$l' is not labels with at most one '...'");
    /* "...": the axes no label names, labelled '0', '1' ... (the leading ones of the longest; right-aligned) */
    $named = fn(string $l) => strlen(str_replace('...', '', $l));
    $ne = 0;
    foreach ($ins as $k => $l) if (str_contains($l, '...')) $ne = \max($ne, $operands[$k]->ndim - $named($l));
    $ell = implode('', array_map(fn($j) => chr(48 + $j), $ne ? range(0, $ne - 1) : []));
    foreach ($ins as $k => $l) {
        if (!str_contains($l, '...')) continue;
        $m = $operands[$k]->ndim - $named($l);
        if ($m < 0) throw new \ValueError("einsum(): '$l' names more axes than the operand's {$operands[$k]->ndim}");
        $ins[$k] = str_replace('...', substr($ell, $ne - $m), $l);
    }
    if ($out === null) {
        $cnt = count_chars(preg_replace('/[0-9]/', '', implode('', $ins)), 1);
        $out = $ell . implode('', array_map('chr', array_keys(array_filter($cnt, fn($c) => $c === 1))));
    } else $out = str_replace('...', $ell, $out);
    if (count(array_unique(str_split($out))) !== strlen($out)) throw new \ValueError("einsum(): the output '$out' repeats a label");
    $size = [];
    foreach ($ins as $k => $l) {
        if (strlen($l) !== $operands[$k]->ndim) throw new \ValueError("einsum(): '$l' names " . strlen($l) . " axes of an operand of {$operands[$k]->ndim}");
        foreach (str_split($l) as $j => $c) {
            if ($l === '') break;
            $d = $operands[$k]->shape[$j];
            if (!isset($size[$c]) || $size[$c] === 1) $size[$c] = $d;
            elseif ($d !== 1 && $d !== $size[$c]) throw new \ValueError("einsum(): label $c has sizes {$size[$c]} and $d");
        }
    }
    foreach ($ins as $k => $l) {   /* size-1 axes broadcast; a repeated label: the diagonal of its two axes */
        $ls = $l === '' ? [] : str_split($l);
        $x = $operands[$k];
        $target = array_map(fn($c) => $size[$c], $ls);
        if ($target !== $x->shape->toArray()) $x = broadcast_to($x, $target);
        while (count(array_unique($ls)) < count($ls)) {
            $j2 = array_key_first(array_diff_key($ls, array_unique($ls)));
            $j1 = array_search($ls[$j2], $ls, true);
            $nd = count($ls);
            $x = sum($x * cast(equal(iota($nd, $j1, $size[$ls[$j1]]), iota($nd, $j2, $size[$ls[$j1]])), $x->dtype), $j2);
            array_splice($ls, $j2, 1);
        }
        $operands[$k] = $x;
        $ins[$k] = implode('', $ls);
    }
    $labels = fn(string $s) => $s === '' ? [] : str_split($s);
    /* sums away the labels of $x ($l) that are not in $keep: [Expression, labels left] */
    $reduce = function (Tensor|Expression $x, array $l, array $keep): array {
        $axes = array_keys(array_filter($l, fn($c) => !in_array($c, $keep, true)));
        return $axes ? [sum($x, $axes), array_values(array_intersect($l, $keep))] : [$x, $l];
    };
    $outL = $labels($out);
    [$acc, $al] = $reduce($operands[0], $labels($ins[0]), array_merge($outL, ...array_map($labels, array_slice($ins, 1))));
    for ($k = 1; $k < count($operands); $k++) {
        $later = array_merge($outL, ...array_map($labels, array_slice($ins, $k + 1)));
        [$b, $bl] = $reduce($operands[$k], $labels($ins[$k]), array_merge($later, $al));
        [$acc, $al] = $reduce($acc, $al, array_merge($later, $bl));
        $batch = array_values(array_filter($al, fn($c) => in_array($c, $bl, true) && in_array($c, $later, true)));
        $con = array_values(array_filter($al, fn($c) => in_array($c, $bl, true) && !in_array($c, $later, true)));
        $am = array_values(array_diff($al, $bl));
        $bn = array_values(array_diff($bl, $al));
        $p = fn(array $ls) => array_product(array_map(fn($c) => $size[$c], $ls));
        $A = reshape(permute_dims($acc, array_map(fn($c) => array_search($c, $al, true), [...$batch, ...$am, ...$con])), [$p($batch), $p($am), $p($con)]);
        $B = reshape(permute_dims($b, array_map(fn($c) => array_search($c, $bl, true), [...$batch, ...$con, ...$bn])), [$p($batch), $p($con), $p($bn)]);
        $al = [...$batch, ...$am, ...$bn];
        $acc = reshape(matmul($A, $B), array_map(fn($c) => $size[$c], $al));
    }
    [$acc, $al] = $reduce($acc, $al, $outL);
    if (count($al) !== count($outL) || array_diff($outL, $al)) throw new \ValueError("einsum(): an output label is not in any operand");
    $perm = array_map(fn($c) => array_search($c, $al, true), $outL);
    return $perm === array_keys($perm) ? $acc + 0 : permute_dims($acc, $perm);
}
