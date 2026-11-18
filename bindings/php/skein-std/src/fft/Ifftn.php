<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;

/** the inverse transforms over several axes (default all) */
final class Ifftn extends Expression
{
    /** the real part (this object) */
    public readonly Expression $real;
    public readonly Expression $imag;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward')
    {
        $f = new Fftn($re, $im, $s, $axes, $norm, true);
        parent::__construct($f);
        $this->real = $this;
        $this->imag = $f->imag;
    }
}
