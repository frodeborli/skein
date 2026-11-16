<?php
namespace Skein;

use Buffers\{DType, Tensor};

/** a or b, of any dtypes (nonzero is true), as Bool */
final class LogicalOr extends Expression
{
    public function __construct(Tensor|Expression $a, Tensor|Expression $b)
    {
        parent::__construct(new BitwiseOr(new Cast($a, DType::Bool), new Cast($b, DType::Bool)));
    }
}
