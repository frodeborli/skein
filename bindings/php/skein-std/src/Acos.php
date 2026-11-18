<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the arc cosine, atan2(sqrt((1 - x)(1 + x)), x); NaN outside [-1, 1] */
final class Acos extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(internal\atan2(new Sqrt((1.0 - $x) * ($x + 1.0)), $x));
    }
}
