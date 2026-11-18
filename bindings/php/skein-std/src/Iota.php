<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\DType;

/** the position of every element along $axis as an integer tensor broadcastable against a tensor of $ndim axes of which $axis has $n elements */
final class Iota extends Expression
{
    public function __construct(int $ndim, int $axis, int $n, DType $dtype = DType::Int64)
    {
        $shape = array_fill(0, $ndim, 1);
        $shape[$axis] = $n;
        parent::__construct(new Reshape(new Arange(0, $n, 1, $dtype), $shape));
    }
}
