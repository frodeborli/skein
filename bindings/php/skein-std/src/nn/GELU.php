<?php
namespace Skein\nn;

use Buffers\DType;
use Skein\{Expression, Input};

/** torch.nn.GELU: 0.5 x (1 + erf(x / sqrt 2)) of $input (default a hole 'x', Float32); $approximate: the tanh form */
final class GELU extends Expression
{
    public function __construct(Expression|string|null $input = null, public readonly bool $approximate = false)
    {
        parent::__construct(\Skein\gelu($input instanceof Expression ? $input : new Input($input ?? 'x', DType::Float32, null), $approximate));
    }
}
