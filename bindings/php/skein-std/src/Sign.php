<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** -1, 0 or 1 (NaN stays NaN) */
final class Sign extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        $s = new Cast(new Less(0, $x), $x->dtype) - new Cast(new Less($x, 0), $x->dtype);
        parent::__construct($x->dtype->isFloatingPoint() ? new Where(new IsNan($x), $x, $s) : $s);
    }
}
