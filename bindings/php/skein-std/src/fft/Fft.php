<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Discrete Fourier transforms (numpy.fft, torch.fft, jax.numpy.fft): compositions of matrix products, reshapes and transposes, so every backend
 * runs them and grad() differentiates them (they are linear).
 *
 * A complex tensor is a pair [real, imaginary] of real tensors of one shape (libskein's backends compute in real dtypes): Fft takes the real
 * part and, optionally, the imaginary part; the object is the real part of the result, ->imag the imaginary part. The transform of length n is
 * the mixed-radix Cooley-Tukey algorithm: n = p m with p the smallest prime factor, a direct transform of length p (a product with the p x p
 * matrix of roots of unity), the twiddle factors, and the transform of length m, recursively; O(n log n) for lengths with small prime factors,
 * O(n p) for a large prime factor p. The roots of unity are computed in Float64 and rounded once to the dtype.
 *
 * norm: 'backward' (the forward transform unscaled, the inverse divided by n: the default of numpy, torch and jax), 'ortho' (both by sqrt(n)),
 * 'forward' (the forward divided by n).
 */

namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\fft\internal\transform;

/** the transform along $axis of the complex (re, im) ($im null: a real input), of length $n (cut or zero-padded) */
final class Fft extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'real';

    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward')
    {
        [$r, $i] = transform($re, $im, $n, $axis, $norm, false);
        parent::__construct($r);
        unset($this->real);   /* (itself: ItselfAs) */
        $this->imag = $i;
    }
}
