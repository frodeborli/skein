<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** whether x is NaN: the only value not equal to itself */
final class IsNan extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new NotEqual($x, $x));
    }
}
