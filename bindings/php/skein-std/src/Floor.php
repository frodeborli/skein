<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** rounding down (integers are returned as they are; infinities and NaN too); the gradient is zero, as in PyTorch */
final class Floor extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x->dtype->isFloatingPoint() ? new Where(new IsFinite($x), new FloorDivide($x, 1), $x) : $x + 0);
    }
}
