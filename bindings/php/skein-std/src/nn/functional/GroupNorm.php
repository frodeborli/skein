<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Mean, Reshape, Rsqrt, Variance};

/**
 * Group normalisation of x [N, C, ...] (torch.nn.functional.group_norm): the C channels in $groups groups, each sample's group normalised with its
 * own mean and variance (no running statistics: the same in training and not), then times $weight, plus $bias ([C] each, optional)
 */
final class GroupNorm extends Expression
{
    public function __construct(Tensor|Expression $x, int $groups, Tensor|Expression|null $weight = null, Tensor|Expression|null $bias = null, float $eps = 1e-5)
    {
        $shape = $x->shape->toArray();
        [$n, $c] = $shape;
        if ($c % $groups) throw new \ValueError("GroupNorm: $c channels do not divide into $groups groups");
        $g = new Reshape($x, [$n, $groups, intdiv((int)array_product(array_slice($shape, 1)), $groups)]);   /* ($n may be symbolic: a batch) */
        $y = new Reshape(($g - new Mean($g, 2, true)) * new Rsqrt(new Variance($g, 2, true) + $eps), $shape);
        $at = array_fill(0, count($shape), 1);
        $at[1] = $c;
        if ($weight !== null) $y = $y * new Reshape($weight, $at);
        if ($bias !== null) $y = $y + new Reshape($bias, $at);
        parent::__construct($y);
    }
}
