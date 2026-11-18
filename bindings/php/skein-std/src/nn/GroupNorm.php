<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};

/** torch.nn.GroupNorm of $input [N, C, ...] (its shape known), the channels in $groups groups; weight [C] (ones), bias [C] (zeros) */
final class GroupNorm extends Expression
{
    public readonly Parameter $weight, $bias;

    public function __construct(public readonly int $groups, int $channels, Expression|Tensor $input, public readonly float $eps = 1e-5, ?string $name = null)
    {
        $this->weight = new Parameter(init\constant([$channels], 1.0), $name === null ? null : "$name.weight");
        $this->bias = new Parameter(init\constant([$channels], 0.0), $name === null ? null : "$name.bias");
        parent::__construct($input, new \Skein\nn\functional\GroupNorm(internal\hole_like($input), $groups, $this->weight, $this->bias, $eps));
    }
}
