<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Helpers of the classes of Skein\fft, not part of the API (they may change without notice): the mixed-radix Cooley-Tukey transform and the
 * moves of an axis to the end and back. See fft/Fft.php for what the transforms are.
 *
 * @internal
 */

namespace Skein\fft\internal;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, MatMul, Pad, Permute, Precision, Reshape, Slice};

/** a matrix product at full Float32 precision (precision 'highest', whatever the graph's): the algorithms here assume it, as LAPACK does */
function mm(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return new MatMul($a, $b, Precision::Highest);
}

/** the p x p matrices cos and sign * sin of 2 pi j k / p (the roots of unity of a transform of length p; sign -1: forward) */
function roots(int $p, int $sign, DType $dt): array
{
    $c = $s = [];
    for ($j = 0; $j < $p; $j++) for ($k = 0; $k < $p; $k++) {
        $a = 2 * M_PI * (($j * $k) % $p) / $p;
        $c[] = cos($a);
        $s[] = $sign * sin($a);
    }
    $t = fn(array $v, array $shape) => Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [count($v)])->convert($dt)->buffer->view($dt, $shape);
    return [$t($c, [$p, $p]), $t($s, [$p, $p])];
}

/** the twiddle factors exp(sign 2 pi i b c / n) of a split n = p m, as [cos, sin] [p, m] (row c, column b) */
function twiddles(int $p, int $m, int $sign, DType $dt): array
{
    $n = $p * $m;
    $c = $s = [];
    for ($i = 0; $i < $p; $i++) for ($b = 0; $b < $m; $b++) {
        $a = 2 * M_PI * (($i * $b) % $n) / $n;
        $c[] = cos($a);
        $s[] = $sign * sin($a);
    }
    $t = fn(array $v) => Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [count($v)])->convert($dt)->buffer->view($dt, [$p, $m]);
    return [$t($c), $t($s)];
}

function smallest_factor(int $n): int
{
    for ($f = 2; $f * $f <= $n; $f++) if ($n % $f === 0) return $f;
    return $n;
}

/** the last two axes swapped */
function swap(Expression $x): Expression
{
    $p = range(0, $x->ndim - 1);
    [$p[$x->ndim - 2], $p[$x->ndim - 1]] = [$p[$x->ndim - 1], $p[$x->ndim - 2]];
    return new Permute($x, $p);
}

/** the unscaled transform of length n along the last axis: [re, im] -> [re, im]; sign -1 forward, +1 inverse */
function dft(Expression $re, Expression $im, int $sign): array
{
    $n = $re->shape[$re->ndim - 1];
    $dt = $re->dtype;
    if ($n <= 1) return [$re, $im];
    $p = smallest_factor($n);
    if ($p === $n || $n <= 8) {   /* direct: x times the matrix of roots (a prime length, or a short one) */
        [$c, $s] = roots($n, $sign, $dt);
        return [mm($re, $c) - mm($im, $s), mm($re, $s) + mm($im, $c)];
    }
    $m = intdiv($n, $p);
    $lead = array_slice($re->shape->toArray(), 0, -1);
    /* x[m a + b] as [.., a (p), b (m)]; the transforms of length p over a (as the last axis), then the twiddles, then of length m over b */
    [$yr, $yi] = dft(swap(new Reshape($re, [...$lead, $p, $m])), swap(new Reshape($im, [...$lead, $p, $m])), $sign);   // [.., b, c]
    [$yr, $yi] = [swap($yr), swap($yi)];                                                                      // [.., c, b]
    [$tc, $ts] = twiddles($p, $m, $sign, $dt);
    [$yr, $yi] = [$yr * $tc - $yi * $ts, $yr * $ts + $yi * $tc];
    [$zr, $zi] = dft($yr, $yi, $sign);                                                                        // [.., c, d]
    /* X[c + p d]: d major */
    return [new Reshape(swap($zr), [...$lead, $n]), new Reshape(swap($zi), [...$lead, $n])];
}

/** $x's axis moved to the end, cut or zero-padded to n */
function to_last(Tensor|Expression $x, int $axis, ?int $n): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    if ($ax < 0 || $ax >= $nd) throw new \ValueError("axis $axis is out of range for $nd axes");
    $perm = [...array_diff(range(0, $nd - 1), [$ax]), $ax];
    $x = new Permute($x, array_values($perm));
    $len = $x->shape[$nd - 1];
    $n ??= $len;
    if ($n < 1) throw new \ValueError("a transform of length $n");
    $keep = array_fill(0, $nd - 1, [null, null]);
    if ($n < $len) return new Slice($x, [...$keep, [0, $n]]);
    if ($n > $len) return new Pad($x, [...array_fill(0, $nd - 1, [0, 0]), [0, $n - $len]]);
    return $x + 0;
}

/** the last axis moved back to $axis */
function from_last(Expression $x, int $axis): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $perm = [];
    for ($a = 0, $j = 0; $a < $nd; $a++) $perm[] = $a === $ax ? $nd - 1 : $j++;
    return new Permute($x, $perm);
}

function scale(int $n, string $norm, bool $inverse): float
{
    return match ($norm) {
        'backward' => $inverse ? 1 / $n : 1.0,
        'forward' => $inverse ? 1.0 : 1 / $n,
        'ortho' => 1 / sqrt($n),
        default => throw new \ValueError("no norm '$norm' (backward, ortho or forward)"),
    };
}

/** the transform along $axis of [re, im] ($im null: a real input), of length $n (cut or zero-padded), scaled by $norm: [re, im] */
function transform(Tensor|Expression $re, Tensor|Expression|null $im, ?int $n, int $axis, string $norm, bool $inverse): array
{
    if (!$re->dtype->isFloatingPoint()) throw new \ValueError('a floating-point tensor expected, ' . $re->dtype->name . ' given');
    $r = to_last($re, $axis, $n);
    $i = $im === null ? $r * 0 : to_last($im, $axis, $n);
    $len = $r->shape[$r->ndim - 1];
    [$xr, $xi] = dft($r, $i, $inverse ? 1 : -1);
    $f = scale($len, $norm, $inverse);
    if ($f != 1.0) [$xr, $xi] = [$xr * $f, $xi * $f];
    return [from_last($xr, $axis), from_last($xi, $axis)];
}

/**
 * (widen round 15) a complex $re (and no $im) becomes its parts: true when it was complex. A transform takes the complex input as one complex
 * tensor or as two real ones (re, im)
 */
function split(Tensor|Expression &$re, Tensor|Expression|null &$im): bool
{
    if (!\Skein\internal\is_complex($re)) return false;
    if ($im !== null) throw new \ValueError('a complex input is one complex tensor, or its real and imaginary parts as two real ones: not a complex one and an imaginary part');
    $im = new \Skein\Imag($re);
    $re = new \Skein\Real($re);
    return true;
}

/** whether a transform's result object is the complex one (its input was complex) */
function is_complex_result(Expression $f): bool
{
    return \Skein\internal\is_complex($f);
}
