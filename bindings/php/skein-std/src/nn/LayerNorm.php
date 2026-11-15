<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Parameter, Input};

/** torch.nn.LayerNorm over the last axis of $input (default a hole 'x' [any, dim]): weight [dim] (ones), bias [dim] (zeros) */
final class LayerNorm extends Expression
{
    public Parameter $weight, $bias;

    public function __construct(int $dim, Expression|string|null $input = null, public readonly float $eps = 1e-5, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        $this->weight = new Parameter("{$n}weight", init\constant([$dim], 1.0));
        $this->bias = new Parameter("{$n}bias", init\constant([$dim], 0.0));
        parent::__construct(\Skein\layer_norm(($input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, [null, $dim])), $this->weight, $this->bias, $eps));
    }
}
