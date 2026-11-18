<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\data;

/**
 * One batch of a Loader: the inputs of a training or evaluation graph (`tokens`, `targets`, and with documents `segments`, `positions`: Int64,
 * [T] or [B, T]) and the number of targets that count (not padding: Loader::IGNORE).
 */
final class Batch
{
    /** @param array<string, \Buffers\Tensor> $inputs */
    public function __construct(public readonly array $inputs, public readonly int $targets)
    {
    }
}
