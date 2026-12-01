<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\fft\internal\transform;

/** Rfft over the last of $axes (default all), then Fft over the others */
final class Rfftn extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'real';

    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $x, ?array $s = null, ?array $axes = null, string $norm = 'backward')
    {
        $axes = array_values($axes ?? ($s === null ? range(0, $x->ndim - 1) : range($x->ndim - count($s), $x->ndim - 1)));
        $k = count($axes) - 1;
        $last = new Rfft($x, $s[$k] ?? null, $axes[$k], $norm);
        [$re, $im] = [$last->real, $last->imag];
        for ($j = 0; $j < $k; $j++) [$re, $im] = transform($re, $im, $s[$j] ?? null, $axes[$j], $norm, false);
        parent::__construct($re);
        unset($this->real);   /* (itself: ItselfAs) */
        $this->imag = $im;
    }
}
