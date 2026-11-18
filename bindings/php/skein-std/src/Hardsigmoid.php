<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch's hardsigmoid: clamp(x / 6 + 1/2, 0, 1) */
final class Hardsigmoid extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Clamp($x / 6.0 + 0.5, 0.0, 1.0));
    }
}
