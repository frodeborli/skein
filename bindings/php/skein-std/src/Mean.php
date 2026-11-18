<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;
use function Skein\internal\reduced_count;

/** the mean over $axis (null: all axes): the sum over the number of elements summed */
final class Mean extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(new Sum($x, $axis, $keepdims) / reduced_count($x, $axis));
    }
}
