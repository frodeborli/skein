<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** exp(x) - 1, accurate near 0 (internal\expm1()) */
final class Expm1 extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(internal\expm1($x));
    }
}
