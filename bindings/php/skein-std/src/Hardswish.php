<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch's hardswish: x hardsigmoid(x) */
final class Hardswish extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x * new Hardsigmoid($x));
    }
}
