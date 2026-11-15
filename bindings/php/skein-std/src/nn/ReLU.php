<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Input};

/** torch.nn.ReLU: max(x, 0) of $input (default a hole 'x', Float32) */
final class ReLU extends Expression
{
    public function __construct(Expression|string|null $input = null)
    {
        parent::__construct(\Skein\relu(($input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, null))));
    }
}
