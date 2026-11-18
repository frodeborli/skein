<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter, Take};
use Skein\train\Rng;

/** torch.nn.Embedding: the rows of weight [num, dim] (normal(0, 1), from $rng) at the integer ids $input (default a hole 'ids') */
final class Embedding extends Expression
{
    public readonly Parameter $weight;

    public function __construct(int $num, int $dim, Expression|Tensor|string|null $input = null, ?Rng $rng = null, ?string $name = null)
    {
        $this->weight = new Parameter(init\normal([$num, $dim], $rng), $name === null ? null : "$name.weight");
        parent::__construct($input ?? 'ids', new Take($this->weight, null, 0));
    }
}
