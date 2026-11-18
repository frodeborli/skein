<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** sinh(x): an odd Taylor polynomial for |x| < 0.5 (of x clamped there), exp(x - log 2) - exp(-x - log 2) beyond (no overflow before sinh's own) */
final class Sinh extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        $n = $x->dtype === \Buffers\DType::Float64 ? 17 : 9;   /* (the last odd power) */
        $c = new Clamp($x, -0.5, 0.5);
        $z = $c * $c;
        $p = 1.0 / internal\factorial($n);
        for ($k = $n - 2; $k >= 1; $k -= 2) $p = $p * $z + 1.0 / internal\factorial($k);
        parent::__construct(new Where(new Less(new Abs($x), 0.5), $p * $c, new Exp($x - M_LN2) - new Exp(-$x - M_LN2)));
    }
}
