<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\fft\internal\transform;

/** the transforms over several axes (default all; $s: their lengths), one after another; $inverse: the inverse ones (Ifftn) */
final class Fftn extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'real';

    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward', bool $inverse = false)
    {
        $axes ??= $s === null ? range(0, $re->ndim - 1) : range($re->ndim - count($s), $re->ndim - 1);
        foreach (array_values($axes) as $j => $ax) [$re, $im] = transform($re, $im, $s[$j] ?? null, $ax, $norm, $inverse);
        parent::__construct($re);
        unset($this->real);   /* (itself: ItselfAs) */
        $this->imag = $im;
    }
}
