<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;

/** Rfftn over the last two axes */
final class Rfft2 extends Expression
{
    use Result;

    public function __construct(Tensor|Expression $x, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward')
    {
        $f = new Rfftn($x, $s, $axes, $norm);
        $this->result($f->real, $f->imag, false);
    }
}
