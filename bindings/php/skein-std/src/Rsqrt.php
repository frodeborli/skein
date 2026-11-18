<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** 1 / sqrt(x) */
final class Rsqrt extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Sqrt(null), new Reciprocal(null));
    }
}
