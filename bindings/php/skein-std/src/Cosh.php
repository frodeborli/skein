<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** cosh(x) = exp(x - log 2) + exp(-x - log 2) (no overflow before cosh's own) */
final class Cosh extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Exp($x - M_LN2) + new Exp(-$x - M_LN2));
    }
}
