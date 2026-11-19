<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * The elements of $x at $indices along $axis (numpy.take_along_axis, torch.gather): $indices has the rank of $x, the other axes broadcast against
 * those of $x; negative indices count from the end. One Take from the flattened $x (its gradient: a scatter_add).
 */
final class TakeAlongAxis extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $indices, int $axis)
    {
        $nd = $x->ndim;
        $ax = $axis < 0 ? $axis + $nd : $axis;
        $xs = $x->shape->toArray();
        if ($indices->ndim !== $nd) throw new \ValueError("TakeAlongAxis: the indices have {$indices->ndim} axes, x $nd");
        $is = $xs;
        $is[$ax] = $indices->shape[$ax];
        $i = new BroadcastTo(new Cast($indices, DType::Int64), $is);
        $i = new Where(new Less($i, 0), $i + $xs[$ax], $i);
        $bad = new LogicalOr(new Less($i, 0), new GreaterEqual($i, $xs[$ax]));
        /* the index into the flattened $x: the sum of each axis' position times its stride, of the index limited to the axis (the same value
         * where it is in range: the limit lets a backend that computes integers in Float32 prove the sum exact, round 73) */
        $i = new Clamp($i, 0, \max(0, $xs[$ax] - 1));
        $flat = null;
        $stride = 1;
        for ($a = $nd - 1; $a >= 0; $a--) {
            $t = ($a === $ax ? $i : new Iota($nd, $a, $is[$a])) * $stride;
            $flat = $flat === null ? $t : $flat + $t;
            $stride *= $xs[$a];
        }
        /* an index out of range made one that Take refuses (else it would pick an element of another row: a silent wrong answer) */
        $flat = new Where($bad, -2 * \max(1, $stride), $flat);
        parent::__construct(new Take(new Reshape($x, [$stride]), $flat, 0));
    }
}
