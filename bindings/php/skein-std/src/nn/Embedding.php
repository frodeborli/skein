<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Parameter, Input};
use Skein\train\Rng;

/** torch.nn.Embedding: the rows of weight [num, dim] (normal(0, 1), from $rng) at the integer ids $input (default a hole 'ids', Int64 [any]) */
final class Embedding extends Expression
{
    public Parameter $weight;

    public function __construct(int $num, int $dim, Expression|string|null $input = null, ?Rng $rng = null, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        $this->weight = new Parameter("{$n}weight", init\normal([$num, $dim], $rng));
        parent::__construct(embedding($input instanceof Expression ? $input : new Input($input ?? 'ids', DType::Int64, [null]), $this->weight));
    }
}
