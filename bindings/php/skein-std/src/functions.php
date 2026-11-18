<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The functions of Skein that are not recipes: the library's random seed, the rotary frequencies as numbers, and the counter blocks random numbers
 * take. Everything that builds a recipe is a class (Skein\Mean, Skein\Relu, Skein\LogSoftmax, ...: one per file, PSR-4).
 */

namespace Skein;

use Buffers\{Buffer, DType, Tensor};

/**
 * Seeds the library's generator (Skein\train\Rng::default(), torch.manual_seed's equivalent): the layers made after it without an Rng of their own
 * get the same starting weights for the same seed, and Dropout the same masks. Returns the generator.
 */
function seed(int $seed): train\Rng
{
    $rng = train\Rng::default();
    [$rng->seed, $rng->offset, $rng->blocksPerStep] = [$seed, 0, 0];   // (a fresh generator: the graphs made after it count their numbers from 0)
    return $rng;
}

/** inverse frequencies of rotary embeddings: theta^(-2i/dim), i = 0 .. dim/2 - 1, as a Float32 Tensor of dim/2 elements (computed in float64 and rounded, as transformers does) */
function rope_inv_freq(int $dim, float $theta = 10000.0): Tensor
{
    $f = [];
    for ($i = 0; $i < $dim; $i += 2) {
        $f[] = 1.0 / ($theta ** ($i / $dim));
    }
    return Buffer::fromString(pack('g*', ...$f), false)->view(DType::Float32, [count($f)]);
}

/** the counter blocks (4 words each) that $values values per element of $shape take from the offset */
function random_blocks(array $shape, int $values = 1): int
{
    return intdiv((int)array_product($shape) * $values + 3, 4);
}
