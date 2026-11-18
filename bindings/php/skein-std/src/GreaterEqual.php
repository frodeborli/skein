<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** a >= b: b <= a (false where either is NaN) */
final class GreaterEqual extends Expression
{
    public function __construct(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b)
    {
        parent::__construct(new LessEqual($b, $a));
    }
}
