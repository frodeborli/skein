<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\nn\internal\pool2d;

/**
 * Max pooling of x [N, C, H, W] over windows of $kernel (stride: the kernel's by default), with $padding of -inf on both sides: the windows are
 * strided slices of x folded with Maximum (the gradient goes to the maximum of each window). torch.nn.functional.max_pool2d
 */
final class MaxPool2d extends Expression
{
    public function __construct(Tensor|Expression $x, array|int $kernel, array|int|null $stride = null, array|int $padding = 0)
    {
        parent::__construct(pool2d($x, $kernel, $stride, $padding, true));
    }
}
