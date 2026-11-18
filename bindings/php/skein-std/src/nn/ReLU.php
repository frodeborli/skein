<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Maximum};

/** torch.nn.ReLU: max(x, 0) of $input (an Expression or Tensor; a name or null: a hole of that name, default 'x') */
final class ReLU extends Expression
{
    public function __construct(Expression|Tensor|string|null $input = null)
    {
        parent::__construct($input ?? 'x', new Maximum(null, 0.0));
    }
}
