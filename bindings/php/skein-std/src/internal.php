<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Helpers of the library's own classes, not part of its API: they may change without notice. (PHP has no private functions; this namespace is
 * where they live.)
 */

namespace Skein\internal;

use Buffers\{DType, Tensor};
use Skein\{Expression, Iota, Less, Pad, Slice, Where};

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

/** a cumulative operation along $axis: log2(n) steps of x op (x shifted by 1, 2, 4 ...), the first k elements kept at step k (Cumsum, Cumprod ...) */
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
        $x = new Where(new Less(new Iota($nd, $ax, $n, DType::Int32), $k), $x, $op($x, new Pad(new Slice($x, $r), $w, 0)));
    }
    return $x + 0;
}

/** a project that runs on the reference backend (small host-side computations of the library: a cast of a row, a table's statistics) */
function reference(): \Skein\Project
{
    static $p = null;
    return $p ??= new \Skein\Project(backend: 'reference');
}

/** atan(x) by Cephes' reductions (|x| > tan(3 pi / 8): pi/2 - atan(1/|x|); above tan(pi / 8), or 0.66 in Float64: pi/4 + atan((|x| - 1) / (|x| + 1)))
 * and polynomial (Float32: atanf's, a few ulp; Float64: atan's rational one); the branch not taken sees safe values, so no NaN reaches the gradient */
function atan(Tensor|Expression $x): Expression
{
    $f64 = $x->dtype === DType::Float64;
    $a = new \Skein\Abs($x);
    $big = new Less(2.414213562373095, $a);
    $mid = new Less($f64 ? 0.66 : 0.4142135623730950, $a);
    $r = new Where($big, -1.0 / new Where($big, $a, 1.0), new Where($mid, ($a - 1.0) / ($a + 1.0), $a));
    $base = new Where($big, M_PI_2, new Where($mid, new \Skein\Full([], M_PI_4, $x->dtype), 0.0));   /* (in x's dtype: two PHP floats alone are Float64) */
    $z = $r * $r;
    if ($f64) {
        $p = ((((-8.750608600031904122785E-1 * $z - 1.615753718733365076637E1) * $z - 7.500855792314704667340E1) * $z - 1.228866684490136173410E2) * $z - 6.485021904942025371773E1);
        $q = (((((($z + 2.485846490142306297962E1) * $z + 1.650270098316988542046E2) * $z + 4.328810604912902668951E2) * $z + 4.853903996359136964868E2) * $z + 1.945506571482613964425E2));
        $v = $base + ($r + $r * $z * $p / $q);
    } else $v = $base + (((8.05374449538e-2 * $z - 1.38776856032e-1) * $z + 1.99777106478e-1) * $z - 3.33329491539e-1) * $z * $r + $r;
    return new Where(new Less($x, 0.0), -$v, $v);
}

/** atan2(y, x), the angle of (x, y) in (-pi, pi]: atan(y / x) moved by pi where x < 0, +-pi/2 where x == 0 (0 at the origin) */
function atan2(Tensor|Expression $y, Tensor|Expression $x): Expression
{
    $zero = new \Skein\Equal($x, 0.0);
    $a = atan($y / new Where($zero, 1.0, $x));
    $axis = new Where(new Less(0.0, $y), M_PI_2, new Where(new Less($y, 0.0), -M_PI_2, 0.0 * $y));
    return new Where(new Less(0.0, $x), $a, new Where(new Less($x, 0.0), new Where(new Less($y, 0.0), $a - M_PI, $a + M_PI), $axis));
}

/** exp(x) - 1, accurate near 0: a Taylor polynomial for |x| < 0.5 (of $x clamped there, so the branch not taken stays finite), exp(x) - 1 beyond */
function expm1(Tensor|Expression $x): Expression
{
    $n = $x->dtype === DType::Float64 ? 17 : 9;
    $c = new \Skein\Clamp($x, -0.5, 0.5);
    $p = 1.0 / factorial($n);
    for ($k = $n - 1; $k >= 1; $k--) $p = $p * $c + 1.0 / factorial($k);
    return new Where(new Less(new \Skein\Abs($x), 0.5), $p * $c, new \Skein\Exp($x) - 1.0);
}

/** k! as a float */
function factorial(int $k): float
{
    $f = 1.0;
    for ($i = 2; $i <= $k; $i++) $f *= $i;
    return $f;
}

/**
 * (widen round 15) whether $x's values are known now: no Input, Parameter, random draw or callback under it, so computing it once gives the
 * values every later run would (the exact-size form of Nonzero, Unique, MaskedSelect counts its results when it is built)
 */
function known_now(Tensor|Expression $x): bool
{
    $seen = [];
    $todo = [$x];
    while ($todo) {
        $e = array_pop($todo);
        if (!$e instanceof Expression || isset($seen[spl_object_id($e)])) continue;
        $seen[spl_object_id($e)] = true;
        if ($e instanceof \Skein\Input || $e instanceof \Skein\Parameter || in_array($e->op, [\Skein\Op::Input, \Skein\Op::Philox, \Skein\Op::Callback], true)) return false;
        foreach ($e->operands as $o) $todo[] = $o;
    }
    return true;
}

/** the static shape of $x (a list of ints), or a ValueError naming $who: data-dependent results need static shapes */
function static_shape(Tensor|Expression $x, string $who): array
{
    $s = $x->shape->toArray();
    foreach ($s as $d) if (!is_int($d)) throw new \ValueError("$who: the operand's shape must be static (a symbolic dimension: give it its size, Graph::withDimensions() does not fix it)");
    return $s;
}

/** the size of a data-dependent result: $size as given (a bound), else the count of $mask computed now; a ValueError when it cannot be known */
function result_size(?int $size, Tensor|Expression $operand, Expression $count, string $who): int
{
    if ($size !== null) {
        if ($size < 0) throw new \ValueError("$who: size must be at least 0, $size given");
        return $size;
    }
    if (!known_now($operand))
        throw new \ValueError("$who: the number of results depends on values known only when the graph runs (it reads an Input, a Parameter, a random draw or a callback). Give size: n, a bound: the result has n rows, ->count says how many of them are valid (jax.numpy's size=)");
    $t = $count->compute();
    return (int)$t->toArray();
}

/**
 * the dtype the positions of $len elements are counted in: Float32 while it holds them exactly (below 2^24: every backend computes it, ggml
 * too, whose integers are Float32 inside), else Float64 (the reference backend, pjrt)
 */
function count_dtype(int $len): DType
{
    return $len < (1 << 24) ? DType::Float32 : DType::Float64;
}

/**
 * the positions of the true elements of a flat Bool $m [L], in order, as n slots: [positions (Int64 [n]: those past the count are 0), the count
 * (Int64, 0-d: may exceed n), valid (Bool [n]: the slot holds a position), the running count less one at each element ([L], in count_dtype(L):
 * exact)]. Counted in count_dtype(L) and cast to Int64 at the end: ggml computes integers in Float32 and refuses integer scatters it cannot
 * prove exact
 */
function compact(Expression $m, int $n): array
{
    $len = $m->shape[0];
    $dt = count_dtype(max($len, $n + 1));
    $mf = new \Skein\Cast($m, $dt);
    $rank = new \Skein\Cumsum($mf) - 1.0;
    $count = new \Skein\Sum($mf);
    $dst = new \Skein\Cast(new Where(new \Skein\LogicalAnd($m, new Less($rank, (float)$n)), $rank, (float)$n), DType::Int64);
    $pos = new Slice(new \Skein\ScatterMax(new \Skein\Full([$n + 1], 0.0, $dt), $dst, new \Skein\Arange(0, $len, 1, $dt)), [[0, $n]]);
    $valid = new Less(new \Skein\Arange(0, $n, 1, $dt), $count);
    return [new \Skein\Cast($pos, DType::Int64), new \Skein\Cast($count, DType::Int64), $valid, $rank];
}

/** (widen round 15) whether $x is of a complex dtype */
function is_complex(Tensor|Expression $x): bool
{
    return in_array($x->dtype?->name, ['Complex64', 'Complex128', 'Complex32', 'BComplex32'], true);
}

/** |z| = k sqrt((re/k)^2 + (im/k)^2), k the larger of |re| and |im| (no overflow, as hypot); 0 at 0, where the gradient is 0 (torch's) */
function complex_abs(Tensor|Expression $z): Expression
{
    $re = new \Skein\Real($z);
    $im = new \Skein\Imag($z);
    $k = new \Skein\Maximum(new \Skein\Abs($re), new \Skein\Abs($im));
    $zero = new \Skein\Equal($k, 0.0);
    $ks = new Where($zero, 1.0, $k);
    $a = $re / $ks;
    $b = $im / $ks;
    return new Where($zero, 0.0, $ks * new \Skein\Sqrt(new Where($zero, 1.0, $a * $a + $b * $b)));   /* (the branch not taken stays finite: no NaN in the gradient) */
}
