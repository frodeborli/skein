<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** a <= b: a < b or a == b (false where either is NaN) */
final class LessEqual extends Expression
{
    public function __construct(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b)
    {
        parent::__construct(new BitwiseOr(new Less($a, $b), new Equal($a, $b)));
    }
}
