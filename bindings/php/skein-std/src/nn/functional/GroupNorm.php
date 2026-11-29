<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\Expression;

/**
 * Group normalisation of x [N, C, ...] (torch.nn.functional.group_norm): the C channels in $groups groups, each sample's group normalised with its
 * own mean and variance (no running statistics: the same in training and not), then times $weight, plus $bias ([C] each, optional). The
 * operation Skein\GroupNorm (its statistics in Float32); a bias without a weight: its composition
 */
final class GroupNorm extends Expression
{
    public function __construct(Tensor|Expression $x, int $groups, Tensor|Expression|null $weight = null, Tensor|Expression|null $bias = null, float $eps = 1e-5)
    {
        $y = new \Skein\GroupNorm($x, $groups, $weight, $weight === null ? null : $bias, $eps);
        if ($weight === null && $bias !== null) {
            $at = array_fill(0, count($x->shape->toArray()), 1);
            $at[1] = $x->shape[1];
            $y = $y + new \Skein\Reshape($bias, $at);
        }
        parent::__construct($y);
    }
}
