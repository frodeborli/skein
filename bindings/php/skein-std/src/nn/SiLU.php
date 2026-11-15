<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Input};

/** torch.nn.SiLU: x sigmoid(x) of $input (default a hole 'x', Float32) */
final class SiLU extends Expression
{
    public function __construct(Expression|string|null $input = null)
    {
        parent::__construct(\Skein\silu(($input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, null))));
    }
}
