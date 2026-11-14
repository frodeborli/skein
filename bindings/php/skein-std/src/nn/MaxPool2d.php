<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.MaxPool2d: the maximum of each window of x [N, C, H, W] (stride: the kernel's by default) */
final class MaxPool2d extends Module
{
    public function __construct(public readonly array|int $kernel, public readonly array|int|null $stride = null, public readonly array|int $padding = 0)
    {
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return max_pool2d($x, $this->kernel, $this->stride, $this->padding);
    }
}
