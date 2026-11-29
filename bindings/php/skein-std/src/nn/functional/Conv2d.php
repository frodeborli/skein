<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\Expression;

/**
 * conv2d (torch.nn.functional.conv2d): x [N, C, H, W], w [O, C / groups, KH, KW] (+ b [O]). The operation Skein\Conv2d: a backend's
 * convolution kernel where it has one, else its composition over the KH KW shifted views
 */
final class Conv2d extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1, int $groups = 1)
    {
        parent::__construct(new \Skein\Conv2d($x, $weight, $bias, $stride, $padding, $dilation, $groups));
    }
}
