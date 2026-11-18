<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter, MatMul, Add, Permute};
use Skein\train\Rng;

/**
 * torch.nn.Linear: x W^T + b, on $input (an Expression or Tensor; a name or null: a hole of that name, default 'x'). weight [out, in], bias [out]
 * (bias: false, none): PyTorch's starting values (init\linear_weights()), from $rng (default the library's: Skein\seed()). Its Parameters are named
 * by the property that holds the layer (parameters(): $this->fc1 gives fc1.weight, fc1.bias); $name overrides that ('fc1': fc1.weight).
 */
final class Linear extends Expression
{
    public readonly Parameter $weight;
    public readonly ?Parameter $bias;

    public function __construct(int $in, int $out, Expression|Tensor|string|null $input = null, bool $bias = true, ?Rng $rng = null, ?string $name = null)
    {
        [$w, $b] = init\linear_weights($in, $out, $rng, $bias);
        $this->weight = new Parameter($w, $name === null ? null : "$name.weight");
        $this->bias = $bias ? new Parameter($b, $name === null ? null : "$name.bias") : null;
        $chain = [new MatMul(null, new Permute($this->weight, [1, 0]))];
        if ($bias) $chain[] = new Add(null, $this->bias);
        parent::__construct($input ?? 'x', ...$chain);
    }
}
