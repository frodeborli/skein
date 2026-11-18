<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the angle of the point (x, y), atan2(y, x), in (-pi, pi]; 0 at the origin (internal\atan2()) */
final class Atan2 extends Expression
{
    public function __construct(Tensor|Expression $y, Tensor|Expression $x)
    {
        parent::__construct(internal\atan2($y, $x));
    }
}
