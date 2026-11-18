<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.SiLU: x sigmoid(x) of $input (default a hole 'x') */
final class SiLU extends Expression
{
    public function __construct(Expression|Tensor|string|null $input = null)
    {
        parent::__construct($input ?? 'x', new \Skein\Silu(null));
    }
}
