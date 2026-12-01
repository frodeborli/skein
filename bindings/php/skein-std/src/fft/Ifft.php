<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\fft\internal\transform;

/** the inverse transform (see Fft) */
final class Ifft extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'real';

    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?int $n = null, int $axis = -1, string $norm = 'backward')
    {
        [$r, $i] = transform($re, $im, $n, $axis, $norm, true);
        parent::__construct($r);
        unset($this->real);   /* (itself: ItselfAs) */
        $this->imag = $i;
    }
}
