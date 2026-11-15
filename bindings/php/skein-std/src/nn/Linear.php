<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Parameter, Input};
use Skein\train\Rng;

/**
 * torch.nn.Linear: x W^T + b (affine()), built on $input (an Expression, or the name of its hole; default a hole 'x' [any, in]). weight [out, in],
 * bias [out]: PyTorch's initialisation (init\linear_weights()), from $rng (default the library's: Skein\seed()). $name: its Parameters' names
 * (name: 'fc1': "fc1.weight", "fc1.bias"; null: "weight", "bias")
 */
final class Linear extends Expression
{
    public Parameter $weight;
    public ?Parameter $bias = null;

    public function __construct(int $in, int $out, Expression|string|null $input = null, bool $bias = true, ?Rng $rng = null, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        [$w, $b] = init\linear_weights($in, $out, $rng, $bias);
        $this->weight = new Parameter("{$n}weight", $w);
        if ($b) $this->bias = new Parameter("{$n}bias", $b);
        parent::__construct(affine(($input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, [null, $in])), $this->weight, $this->bias));
    }
}
