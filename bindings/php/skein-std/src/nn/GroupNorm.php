<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.GroupNorm: x [N, C, ...], the channels in $groups groups; weight [C] (ones), bias [C] (zeros) */
final class GroupNorm extends Module
{
    public Tensor|Expression $weight, $bias;

    public function __construct(public readonly int $groups, int $channels, public readonly float $eps = 1e-5)
    {
        $this->weight = init\constant([$channels], 1.0);
        $this->bias = init\constant([$channels], 0.0);
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return group_norm($x, $this->groups, $this->weight, $this->bias, $this->eps);
    }
}
