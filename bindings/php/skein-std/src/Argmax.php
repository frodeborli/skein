<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * The index of the first maximum along $axis, as Int64 (what torch.argmax returns): the smallest index whose value equals the maximum. A NaN
 * along the axis: the first NaN (NumPy's, torch's).
 */
final class Argmax extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1)
    {
        $nd = $x->ndim;
        $ax = $axis < 0 ? $axis + $nd : $axis;
        $n = $x->shape[$ax];
        $shape = array_fill(0, $nd, 1);
        $shape[$ax] = $n;
        $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), $shape);   // Int32: a 64-bit integer max is not available everywhere, and no axis has 2^31 entries
        $first = static fn($v) => new Cast(new Min(new Where(new Equal($v, new Max($v, $ax, true)), $idx, $n), $ax), DType::Int64);
        $r = $first($x);
        // a NaN along the axis: max() is NaN there and nothing equals it, so $r is n; then the first NaN
        parent::__construct($x->dtype->isFloatingPoint() ? new Where(new Equal($r, $n), $first(new Cast(new IsNan($x), DType::Float32)), $r) : $r);
    }
}
