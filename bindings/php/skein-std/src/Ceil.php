<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** rounding up: -floor(-x) */
final class Ceil extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x->dtype->isFloatingPoint() ? new Neg(new Floor(new Neg($x))) : $x + 0);
    }
}
