<?php
namespace Skein\nn;

use Skein\Expression;

/** torch.nn.AvgPool2d: the mean of each window of $input [N, C, H, W] (stride: the kernel's by default) */
final class AvgPool2d extends Expression
{
    public function __construct(public readonly array|int $kernel, Expression $input, public readonly array|int|null $stride = null, public readonly array|int $padding = 0)
    {
        parent::__construct(avg_pool2d($input, $kernel, $stride, $padding));
    }
}
