<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** a and b, of any dtypes (nonzero is true), as Bool */
final class LogicalAnd extends Expression
{
    public function __construct(Tensor|Expression $a, Tensor|Expression $b)
    {
        parent::__construct(new BitwiseAnd(new Cast($a, DType::Bool), new Cast($b, DType::Bool)));
    }
}
