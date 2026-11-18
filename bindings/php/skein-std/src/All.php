<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** whether all of the elements along $axis (null: all axes) are nonzero: no zero among them. An empty reduction is true, as in NumPy */
final class All extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(new Equal(new Sum(new Cast(new LogicalNot($x), DType::Int32), $axis, $keepdims), 0));
    }
}
