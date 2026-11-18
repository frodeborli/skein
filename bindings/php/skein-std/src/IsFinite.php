<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** neither NaN nor infinite: x - x is exactly 0 then */
final class IsFinite extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Equal($x - $x, 0));
    }
}
