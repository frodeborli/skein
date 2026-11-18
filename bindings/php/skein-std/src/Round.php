<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** rounding to the nearest integer, halves to the even one (numpy.round, torch.round) */
final class Round extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        if (!$x->dtype->isFloatingPoint()) {
            parent::__construct($x + 0);
            return;
        }
        $f = new Floor($x);
        $d = $x - $f;
        $up = new LogicalOr(new Less(0.5, $d), new LogicalAnd(new Equal($d, 0.5), new Equal(new Remainder($f, 2), 1)));   // above the half, or the half of an odd floor
        parent::__construct(new Where($up, $f + 1, $f));
    }
}
