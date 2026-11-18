<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** tan(x) = sin(x) / cos(x) */
final class Tan extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Sin($x) / new Cos($x));
    }
}
