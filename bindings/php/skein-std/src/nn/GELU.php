<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.GELU: 0.5 x (1 + erf(x / sqrt 2)) of $input (default a hole 'x'); $approximate: the tanh form */
final class GELU extends Expression
{
    public function __construct(Expression|Tensor|string|null $input = null, public readonly bool $approximate = false)
    {
        parent::__construct($input ?? 'x', new \Skein\Gelu(null, $approximate));
    }
}
