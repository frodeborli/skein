<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** a cache [B, H, MAX, D] with $new [B, H, T, D] written at the positions $positions (Int64 [T], distinct, inside the cache): T tokens at once, as a product with a one-hot matrix */
final class CacheSetChunk extends Expression
{
    public function __construct(Tensor|Expression $cache, Tensor|Expression $new, Tensor|Expression $positions, int $axis = 2)
    {
        $max = $cache->shape[$axis];
        $t = $new->shape[$axis];
        $onehot = new Cast(new Equal(new Reshape(new Iota(1, 0, $max), [1, $max]), new Reshape($positions, [$t, 1])), $cache->dtype ?? DType::Float32);   // [T, MAX]
        $covered = new Reshape(new Sum($onehot, 0), [1, 1, $max, 1]);
        parent::__construct($cache * (1.0 - $covered) + new MatMul(new Reshape(new Permute($onehot, [1, 0]), [1, 1, $max, $t]), $new));
    }
}
