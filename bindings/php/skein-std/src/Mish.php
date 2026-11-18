<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** x tanh(softplus(x)) (Misra 2019) */
final class Mish extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x * new Tanh(new Softplus($x)));
    }
}
