<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** whether x is infinite (either sign) */
final class IsInf extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Equal(new Abs($x), INF));
    }
}
