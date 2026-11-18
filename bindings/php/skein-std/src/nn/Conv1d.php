<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};
use Skein\train\Rng;

/**
 * torch.nn.Conv1d (groups 1) on $input [N, C, L] (an Expression of known L, or a Tensor). weight [out, in, k], bias [out]: PyTorch's starting
 * values (init\conv1d_weights()), from $rng (default the library's)
 */
final class Conv1d extends Expression
{
    public readonly Parameter $weight;
    public readonly ?Parameter $bias;

    public function __construct(int $in, int $out, int $kernel, Expression|Tensor $input, int $stride = 1, int $padding = 0, int $dilation = 1, bool $bias = true,
        ?Rng $rng = null, ?string $name = null)
    {
        [$w, $b] = init\conv1d_weights($in, $out, $kernel, $rng, $bias);
        $this->weight = new Parameter($w, $name === null ? null : "$name.weight");
        $this->bias = $bias ? new Parameter($b, $name === null ? null : "$name.bias") : null;
        parent::__construct($input, new functional\Conv1d(internal\hole_like($input), $this->weight, $this->bias, $stride, $padding, $dilation));
    }
}
