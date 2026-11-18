<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};

/** torch.nn.LayerNorm over the last axis of $input (default a hole 'x'): weight [dim] (ones), bias [dim] (zeros) */
final class LayerNorm extends Expression
{
    public readonly Parameter $weight, $bias;

    public function __construct(int $dim, Expression|Tensor|string|null $input = null, public readonly float $eps = 1e-5, ?string $name = null)
    {
        $this->weight = new Parameter(init\constant([$dim], 1.0), $name === null ? null : "$name.weight");
        $this->bias = new Parameter(init\constant([$dim], 0.0), $name === null ? null : "$name.bias");
        parent::__construct($input ?? 'x', new \Skein\LayerNorm(null, $this->weight, $this->bias, $eps));
    }
}
