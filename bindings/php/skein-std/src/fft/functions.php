<?php
/**
 * Discrete Fourier transforms (numpy.fft, torch.fft, jax.numpy.fft): compositions of matrix products, reshapes and transposes, so every backend
 * runs them and grad() differentiates them (they are linear).
 *
 * A complex tensor is a pair [real, imaginary] of real tensors of one shape (libskein's backends compute in real dtypes): fft() takes the real
 * part and, optionally, the imaginary part, and returns the pair. The transform of length n is the mixed-radix Cooley-Tukey algorithm: n = p m
 * with p the smallest prime factor, a direct transform of length p (a product with the p x p matrix of roots of unity), the twiddle factors,
 * and the transform of length m, recursively; O(n log n) for lengths with small prime factors, O(n p) for a large prime factor p. The roots
 * of unity are computed in Float64 and rounded once to the dtype.
 *
 * norm: 'backward' (the forward transform unscaled, the inverse divided by n: the default of numpy, torch and jax), 'ortho' (both by sqrt(n)),
 * 'forward' (the forward divided by n).
 */

namespace Skein\fft;

use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use function Skein\{concat, flip, matmul, pad, permute_dims, reshape, slice};

/** a matrix product at full Float32 precision (precision 'highest', whatever the graph's): the algorithms here assume it, as LAPACK does */
function mm(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return matmul($a, $b, 'highest');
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
    return permute_dims($x, $p);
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
    [$yr, $yi] = dft(swap(reshape($re, [...$lead, $p, $m])), swap(reshape($im, [...$lead, $p, $m])), $sign);   // [.., b, c]
    [$yr, $yi] = [swap($yr), swap($yi)];                                                                      // [.., c, b]
    [$tc, $ts] = twiddles($p, $m, $sign, $dt);
    [$yr, $yi] = [$yr * $tc - $yi * $ts, $yr * $ts + $yi * $tc];
    [$zr, $zi] = dft($yr, $yi, $sign);                                                                        // [.., c, d]
    /* X[c + p d]: d major */
    return [reshape(swap($zr), [...$lead, $n]), reshape(swap($zi), [...$lead, $n])];
}

/** $x's axis moved to the end, cut or zero-padded to n */
function to_last(Tensor|Expression $x, int $axis, ?int $n): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    if ($ax < 0 || $ax >= $nd) throw new \ValueError("axis $axis is out of range for $nd axes");
    $perm = [...array_diff(range(0, $nd - 1), [$ax]), $ax];
    $x = permute_dims($x, array_values($perm));
    $len = $x->shape[$nd - 1];
    $n ??= $len;
    if ($n < 1) throw new \ValueError("a transform of length $n");
    $keep = array_fill(0, $nd - 1, [null, null]);
    if ($n < $len) return slice($x, [...$keep, [0, $n]]);
    if ($n > $len) return pad($x, [...array_fill(0, $nd - 1, [0, 0]), [0, $n - $len]]);
    return $x + 0;
}

/** the last axis moved back to $axis */
function from_last(Expression $x, int $axis): Expression
{
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $perm = [];
    for ($a = 0, $j = 0; $a < $nd; $a++) $perm[] = $a === $ax ? $nd - 1 : $j++;
    return permute_dims($x, $perm);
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

/** the transform along $axis of the complex [re, im] ($im null: a real input), of length $n (cut or zero-padded): [re, im] */
function fft(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward'): array
{
    return transform($re, $im, $n, $axis, $norm, false);
}

/** the inverse transform: [re, im] */
function ifft(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward'): array
{
    return transform($re, $im, $n, $axis, $norm, true);
}

/** the transform of a real input, its n/2 + 1 non-negative frequencies: [re, im] */
function rfft(Tensor|Expression $x, ?int $n = null, int $axis = -1, string $norm = 'backward'): array
{
    [$re, $im] = transform($x, null, $n, $axis, $norm, false);
    $len = $n ?? $x->shape[$axis < 0 ? $axis + $x->ndim : $axis];
    $nd = $x->ndim;
    $ax = $axis < 0 ? $axis + $nd : $axis;
    $r = array_fill(0, $nd, [null, null]);
    $r[$ax] = [0, intdiv($len, 2) + 1];
    return [slice($re, $r), slice($im, $r)];
}

/**
 * The inverse of rfft(): the real signal of length $n (default 2 (m - 1), m the input's length) whose spectrum is the Hermitian extension of
 * the n/2 + 1 given frequencies (the imaginary parts of the zero and the Nyquist frequency do not count, as in numpy)
 */
function irfft(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward'): Expression
{
    $nd = $re->ndim;
    $m = $re->shape[$axis < 0 ? $axis + $nd : $axis];
    $n ??= 2 * ($m - 1);
    $h = intdiv($n, 2) + 1;
    $r = to_last($re, $axis, $h);
    $i = $im === null ? $r * 0 : to_last($im, $axis, $h);
    /* X[k] for k > n/2 is conj(X[n - k]): the frequencies 1 .. (n - 1) / 2, reversed */
    $keep = array_fill(0, $nd - 1, [null, null]);
    $tail = intdiv($n - 1, 2);
    if ($tail > 0) {
        $rr = flip(slice($r, [...$keep, [1, 1 + $tail]]), [$nd - 1]);
        $ri = flip(slice($i, [...$keep, [1, 1 + $tail]]), [$nd - 1]);
        $r = concat([$r, $rr], $nd - 1);
        $i = concat([$i, -$ri], $nd - 1);
    }
    [$xr] = dft($r, $i, 1);
    $f = scale($n, $norm, true);
    return from_last($f != 1.0 ? $xr * $f : $xr, $axis);
}

/** the transforms over several axes (default all): fftn / ifftn, [re, im] */
function fftn(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward', bool $inverse = false): array
{
    $axes ??= $s === null ? range(0, $re->ndim - 1) : range($re->ndim - count($s), $re->ndim - 1);
    foreach (array_values($axes) as $j => $ax) [$re, $im] = transform($re, $im, $s[$j] ?? null, $ax, $norm, $inverse);
    return [$re, $im];
}

function ifftn(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward'): array
{
    return fftn($re, $im, $s, $axes, $norm, true);
}

function fft2(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward'): array
{
    return fftn($re, $im, $s, $axes, $norm);
}

function ifft2(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward'): array
{
    return fftn($re, $im, $s, $axes, $norm, true);
}

/** rfft over the last of $axes, then fft over the others */
function rfftn(Tensor|Expression $x, ?array $s = null, ?array $axes = null, string $norm = 'backward'): array
{
    $axes = array_values($axes ?? ($s === null ? range(0, $x->ndim - 1) : range($x->ndim - count($s), $x->ndim - 1)));
    $k = count($axes) - 1;
    [$re, $im] = rfft($x, $s[$k] ?? null, $axes[$k], $norm);
    for ($j = 0; $j < $k; $j++) [$re, $im] = transform($re, $im, $s[$j] ?? null, $axes[$j], $norm, false);
    return [$re, $im];
}

/** ifft over all but the last of $axes, then irfft over the last ($s: the output's lengths) */
function irfftn(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward'): Expression
{
    $axes = array_values($axes ?? ($s === null ? range(0, $re->ndim - 1) : range($re->ndim - count($s), $re->ndim - 1)));
    $k = count($axes) - 1;
    $im ??= $re * 0;
    for ($j = 0; $j < $k; $j++) [$re, $im] = transform($re, $im, $s[$j] ?? null, $axes[$j], $norm, true);
    return irfft($re, $im, $s[$k] ?? null, $axes[$k], $norm);
}

function rfft2(Tensor|Expression $x, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward'): array
{
    return rfftn($x, $s, $axes, $norm);
}

function irfft2(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward'): Expression
{
    return irfftn($re, $im, $s, $axes, $norm);
}
