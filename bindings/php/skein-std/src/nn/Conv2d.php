<?php
namespace Skein\nn;

use Skein\{Expression, Parameter};
use Skein\train\Rng;

/**
 * torch.nn.Conv2d (groups 1) built on $input [N, C, H, W] (an Expression of known H and W: a hole of its own would not say them). weight [out, in,
 * kh, kw], bias [out]: PyTorch's initialisation (init\conv2d_weights()), from $rng (default the library's)
 */
final class Conv2d extends Expression
{
    public Parameter $weight;
    public ?Parameter $bias = null;

    public function __construct(int $in, int $out, array|int $kernel, Expression $input, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1,
        bool $bias = true, ?Rng $rng = null, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        [$w, $b] = init\conv2d_weights($in, $out, $kernel, $rng, $bias);
        $this->weight = new Parameter("{$n}weight", $w);
        if ($b) $this->bias = new Parameter("{$n}bias", $b);
        parent::__construct(conv2d($input, $this->weight, $this->bias, $stride, $padding, $dilation));
    }
}
