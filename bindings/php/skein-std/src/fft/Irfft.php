<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\{BroadcastTo, Concat, Expression, Flip, Slice};
use function Skein\fft\internal\{dft, from_last, scale, to_last};

/**
 * The inverse of Rfft: the real signal of length $n (default 2 (m - 1), m the input's length) whose spectrum is the Hermitian extension of the
 * n/2 + 1 given frequencies (the imaginary parts of the zero and the Nyquist frequency do not count, as in numpy)
 */
final class Irfft extends Expression
{
    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward')
    {
        internal\split($re, $im);   /* (a complex input: its parts) */
        if ($im !== null && $im->shape->toArray() !== $re->shape->toArray()) {   /* (one complex operand, as torch.complex(re, im) makes: its shape the
            * broadcast of both whether or not the frequencies read come from im; round 74: n 1 reads no imaginary part, and an im broadcast to 2^41
            * elements gave an x-shaped result where torch fails) */
            $shape = \Skein\linalg\internal\broadcast_shape($re->shape->toArray(), $im->shape->toArray());
            $re = new BroadcastTo($re, $shape);
            $im = new BroadcastTo($im, $shape);
        }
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
            $rr = new Flip(new Slice($r, [...$keep, [1, 1 + $tail]]), [$nd - 1]);
            $ri = new Flip(new Slice($i, [...$keep, [1, 1 + $tail]]), [$nd - 1]);
            $r = new Concat([$r, $rr], $nd - 1);
            $i = new Concat([$i, -$ri], $nd - 1);
        }
        [$xr] = dft($r, $i, 1);
        $f = scale($n, $norm, true);
        parent::__construct(from_last($f != 1.0 ? $xr * $f : $xr, $axis));
    }
}
