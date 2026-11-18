<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};
use Skein\train\Rng;

/**
 * torch.nn.Conv2d (groups 1) on $input [N, C, H, W] (an Expression of known H and W, or a Tensor). weight [out, in, kh, kw], bias [out]: PyTorch's
 * starting values (init\conv2d_weights()), from $rng (default the library's)
 */
final class Conv2d extends Expression
{
    public readonly Parameter $weight;
    public readonly ?Parameter $bias;

    public function __construct(int $in, int $out, array|int $kernel, Expression|Tensor $input, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1,
        bool $bias = true, ?Rng $rng = null, ?string $name = null)
    {
        [$w, $b] = init\conv2d_weights($in, $out, $kernel, $rng, $bias);
        $this->weight = new Parameter($w, $name === null ? null : "$name.weight");
        $this->bias = $bias ? new Parameter($b, $name === null ? null : "$name.bias") : null;
        parent::__construct($input, new \Skein\nn\functional\Conv2d(internal\hole_like($input), $this->weight, $this->bias, $stride, $padding, $dilation));
    }
}
