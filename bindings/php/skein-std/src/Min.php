<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the minimum along $axis (null: all axes): -max(-x) */
final class Min extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(new Neg(new Max(new Neg($x), $axis, $keepdims)));
    }
}
