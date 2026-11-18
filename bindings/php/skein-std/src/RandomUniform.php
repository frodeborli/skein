<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * Uniform random numbers in [$lo, $hi) of $shape from Philox bits ($seed, the counter $offset in blocks of 4 words): the top 24 bits of each word
 * over 2^24 (Float32's resolution), then scaled. Uses random_blocks($shape) counter blocks from $offset.
 */
final class RandomUniform extends Expression
{
    public function __construct(Tensor|Expression|int $seed, Tensor|Expression|int $offset, array $shape, float $lo = 0.0, float $hi = 1.0, DType $dtype = DType::Float32)
    {
        $u = new Cast(new BitwiseRightShift(new Philox($seed, $offset, $shape), new Cast(8, DType::UInt32)), DType::Float32) * (1.0 / 16777216.0);
        if ($lo != 0.0 || $hi != 1.0) $u = $u * ($hi - $lo) + $lo;
        parent::__construct(new Cast($u, $dtype));
    }
}
