<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the standard deviation: the square root of the Variance */
final class Std extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false, int $correction = 0)
    {
        parent::__construct(new Variance($x, $axis, $keepdims, $correction), new Sqrt(null));
    }
}
