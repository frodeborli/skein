<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** every slice along $axis repeated $times times in a row (numpy.repeat / torch.repeat_interleave): [a, b] with times 2 -> [a, a, b, b] */
final class RepeatInterleave extends Expression
{
    public function __construct(Tensor|Expression $x, int $times, int $axis)
    {
        if ($times === 1) {
            parent::__construct($x);
            return;
        }
        $ax = $axis < 0 ? $axis + $x->ndim : $axis;
        $shape = $x->shape->toArray();
        $before = array_slice($shape, 0, $ax + 1);
        $after = array_slice($shape, $ax + 1);
        $joined = [...array_slice($shape, 0, $ax), $shape[$ax] * $times];
        /* a new axis of 1 after $axis, broadcast to $times, then joined with $axis */
        $expanded = new Reshape($x, [...$before, 1, ...$after]);
        parent::__construct(new Reshape(new BroadcastTo($expanded, [...$before, $times, ...$after]), [...$joined, ...$after]));
    }
}
