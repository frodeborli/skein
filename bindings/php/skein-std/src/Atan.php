<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the arc tangent, in (-pi/2, pi/2) (Float32: within a few ulp; internal\atan()) */
final class Atan extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(internal\atan($x));
    }
}
