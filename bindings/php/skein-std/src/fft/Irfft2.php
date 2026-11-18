<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;

/** Irfftn over the last two axes */
final class Irfft2 extends Expression
{
    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, array $axes = [-2, -1], string $norm = 'backward')
    {
        parent::__construct(new Irfftn($re, $im, $s, $axes, $norm));
    }
}
