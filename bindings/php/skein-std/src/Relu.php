<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** max(x, 0): torch's relu */
final class Relu extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Maximum(null, 0.0));
    }
}
