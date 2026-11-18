<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** whether any of the elements along $axis (null: all axes) is nonzero: a count of them, above 0. An empty reduction is false, as in NumPy */
final class Any extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(new Less(0, new Sum(new Cast(new Cast($x, DType::Bool), DType::Int32), $axis, $keepdims)));
    }
}
