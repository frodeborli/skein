<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** a > b: b < a */
final class Greater extends Expression
{
    public function __construct(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b)
    {
        parent::__construct(new Less($b, $a));
    }
}
