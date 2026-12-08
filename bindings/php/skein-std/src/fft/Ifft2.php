<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;

/** the inverse transform over the last two axes */
final class Ifft2 extends Expression
{
    use Result;

    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward')
    {
        $f = new Fftn($re, $im, $s, $axes, $norm, true);
        $this->result($f->real, $f->imag, internal\is_complex_result($f));
    }
}
