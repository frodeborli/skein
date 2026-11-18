<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** a cache [B, H, MAX, D] with $new [B, H, 1, D] written at $position (an Int64 tensor of one element, or a 0-d one): a static-shape update, the same graph for every position */
final class CacheSet extends Expression
{
    public function __construct(Tensor|Expression $cache, Tensor|Expression $new, Tensor|Expression $position, int $axis = 2)
    {
        $at = new Equal(new Iota($cache->ndim, $axis, $cache->shape[$axis]), new Reshape($position, []));
        parent::__construct(new Where($at, $new, $cache));
    }
}
