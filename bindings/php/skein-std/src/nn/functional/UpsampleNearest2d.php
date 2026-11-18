<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{BroadcastTo, Expression, Reshape};

/** x [N, C, H, W] made $scale times larger in H and W, each value repeated (torch's interpolate, mode 'nearest', an integer scale) */
final class UpsampleNearest2d extends Expression
{
    public function __construct(Tensor|Expression $x, int $scale)
    {
        [$n, $c, $h, $w] = $x->shape->toArray();
        $r = new BroadcastTo(new Reshape($x, [$n, $c, $h, 1, $w, 1]), [$n, $c, $h, $scale, $w, $scale]);
        parent::__construct(new Reshape($r, [$n, $c, $h * $scale, $w * $scale]));
    }
}
