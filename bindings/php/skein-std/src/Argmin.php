<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** the index of the first minimum along $axis, as Int64 (torch.argmin); a NaN along the axis: the first NaN */
final class Argmin extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1)
    {
        $nd = $x->ndim;
        $ax = $axis < 0 ? $axis + $nd : $axis;
        $n = $x->shape[$ax];
        $r = new Cast(new Min(new Where(new Equal($x, new Min($x, $ax, true)), new Iota($nd, $ax, $n, DType::Int32), $n), $ax), DType::Int64);
        parent::__construct($x->dtype->isFloatingPoint() ? new Where(new Equal($r, $n), new Argmax(new Cast(new IsNan($x), DType::Float32), $ax), $r) : $r);
    }
}
