<?php
namespace Skein\nn;

use Skein\{Expression, Parameter};

/** torch.nn.GroupNorm of $input [N, C, ...] (its shape known), the channels in $groups groups; weight [C] (ones), bias [C] (zeros) */
final class GroupNorm extends Expression
{
    public Parameter $weight, $bias;

    public function __construct(public readonly int $groups, int $channels, Expression $input, public readonly float $eps = 1e-5, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        $this->weight = new Parameter("{$n}weight", init\constant([$channels], 1.0));
        $this->bias = new Parameter("{$n}bias", init\constant([$channels], 0.0));
        parent::__construct(group_norm($input, $groups, $this->weight, $this->bias, $eps));
    }
}
