<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;

/** the transform over the last two axes (Fftn of two axes) */
final class Fft2 extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'real';

    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward')
    {
        $f = new Fftn($re, $im, $s, $axes, $norm);
        parent::__construct($f);
        unset($this->real);   /* (itself: ItselfAs) */
        $this->imag = $f->imag;
    }
}
