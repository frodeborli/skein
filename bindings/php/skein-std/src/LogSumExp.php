<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** log(sum(exp(x))) along $axis without overflow: the maximum taken out first (a slice of -inf stays -inf) */
final class LogSumExp extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false)
    {
        $m = new Max($x, $axis, true);
        $m = new Where(new Equal($m, -INF), 0, $m);
        $r = new Log(new Sum(new Exp($x - $m), $axis, $keepdims));
        parent::__construct($r + ($keepdims ? $m : new Reshape($m, $r->shape->toArray())));
    }
}
