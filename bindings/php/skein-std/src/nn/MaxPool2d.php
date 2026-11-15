<?php
namespace Skein\nn;

use Skein\Expression;

/** torch.nn.MaxPool2d: the maximum of each window of $input [N, C, H, W] (stride: the kernel's by default) */
final class MaxPool2d extends Expression
{
    public function __construct(public readonly array|int $kernel, Expression $input, public readonly array|int|null $stride = null, public readonly array|int $padding = 0)
    {
        parent::__construct(max_pool2d($input, $kernel, $stride, $padding));
    }
}
