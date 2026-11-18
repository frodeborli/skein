<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** x / (1 + |x|) */
final class Softsign extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x / (new Abs($x) + 1.0));
    }
}
