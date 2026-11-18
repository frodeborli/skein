<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.MaxPool2d: the maximum of each window of $input [N, C, H, W] (its shape known; stride: the kernel's by default) */
final class MaxPool2d extends Expression
{
    public function __construct(public readonly array|int $kernel, Expression|Tensor $input, public readonly array|int|null $stride = null, public readonly array|int $padding = 0)
    {
        parent::__construct($input, new \Skein\nn\functional\MaxPool2d(internal\hole_like($input), $kernel, $stride, $padding));
    }
}
