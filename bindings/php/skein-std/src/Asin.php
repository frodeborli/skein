<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the arc sine, atan2(x, sqrt((1 - x)(1 + x))); NaN outside [-1, 1] */
final class Asin extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(internal\atan2($x, new Sqrt((1.0 - $x) * ($x + 1.0))));
    }
}
