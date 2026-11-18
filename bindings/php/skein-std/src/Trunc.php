<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** rounding towards zero */
final class Trunc extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x->dtype->isFloatingPoint() ? new Where(new Less($x, 0), new Ceil($x), new Floor($x)) : $x + 0);
    }
}
