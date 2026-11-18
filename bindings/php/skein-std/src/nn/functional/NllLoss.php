<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Reshape, TakeAlongAxis};
use function Skein\nn\internal\reduce_loss;

/** -input[i, target_i] of log-probabilities $input [N, C] and Int64 class indices $target [N]: F.nll_loss (no weights, no ignore_index) */
final class NllLoss extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean')
    {
        $n = $target->shape->toArray()[0];
        $picked = new TakeAlongAxis($input, new Reshape($target, [$n, 1]), 1);
        parent::__construct(reduce_loss(-new Reshape($picked, [$n]), $reduction));
    }
}
