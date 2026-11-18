<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\nn\internal\pool2d;

/**
 * Average pooling of x [N, C, H, W] over windows of $kernel (stride: the kernel's by default), with $padding of zeros on both sides, divided by
 * the whole window (torch's count_include_pad): the windows are strided slices of x, summed. torch.nn.functional.avg_pool2d
 */
final class AvgPool2d extends Expression
{
    public function __construct(Tensor|Expression $x, array|int $kernel, array|int|null $stride = null, array|int $padding = 0)
    {
        parent::__construct(pool2d($x, $kernel, $stride, $padding, false));
    }
}
