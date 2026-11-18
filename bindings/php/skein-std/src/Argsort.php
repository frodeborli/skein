<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the indices that sort $x along $axis (Int64; a stable sort): Sort's indices */
final class Argsort extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1, bool $descending = false)
    {
        parent::__construct((new Sort($x, $axis, $descending))->indices);
    }
}
