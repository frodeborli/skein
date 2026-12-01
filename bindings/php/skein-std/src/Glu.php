<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch's glu: the first half of $axis times the sigmoid of the second (the axis's size even) */
final class Glu extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1)
    {
        $nd = $x->ndim;
        $a = $axis < 0 ? $axis + $nd : $axis;
        $n = $x->shape[$a];
        if (!is_int($n) || $n % 2) throw new \ValueError("Glu: axis $axis must have a known, even size" . (is_int($n) ? ", not $n" : ''));
        $half = static fn(int $from) => new Slice($x, [...array_fill(0, $a, [null, null]), [$from, $from + intdiv($n, 2)]]);
        parent::__construct($half(0) * new Sigmoid($half(intdiv($n, 2))));
    }
}
