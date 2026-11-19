<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** whether all of the elements along $axis (null: all axes) are nonzero: no zero among them. An empty reduction is true, as in NumPy. The zeros
 * are counted in Float32: a count of ones is never rounded to 0, and ggml (which computes integers in Float32) runs it at any size (round 73:
 * an Int32 count of 28M gradients was refused there, past 2^24) */
final class All extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(new Equal(new Sum(new Cast(new LogicalNot($x), DType::Float32), $axis, $keepdims), 0.0));
    }
}
