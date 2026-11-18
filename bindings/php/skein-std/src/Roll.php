<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch.roll: the elements shifted by $shifts along $axis (one shift per axis; no axis: the flattened tensor, then its shape again), the ones
 * that leave at one end coming in at the other; the sizes of those axes must be known */
final class Roll extends Expression
{
    public function __construct(Tensor|Expression $x, int|array $shifts, int|array|null $axis = null)
    {
        if ($axis === null) {
            $shape = $x->shape->toArray();
            $n = array_product($shape);
            if (!is_array($shifts) || count($shifts) === 1) {
                parent::__construct(new Reshape(new Roll(new Reshape($x, [-1]), is_array($shifts) ? $shifts[0] : $shifts, 0), $shape));
                return;
            }
            throw new \ValueError('Roll: several shifts need their axes');
        }
        $shifts = (array)$shifts; $axes = (array)$axis;
        if (count($shifts) !== count($axes)) throw new \ValueError('Roll: one shift per axis: ' . count($shifts) . ' shifts, ' . count($axes) . ' axes');
        $nd = $x->ndim;
        foreach ($axes as $k => $a) {
            $a = $a < 0 ? $a + $nd : $a;
            $n = $x->shape[$a];
            if (!is_int($n)) throw new \ValueError("Roll: axis $a must have a known size");
            $s = $n ? (($shifts[$k] % $n) + $n) % $n : 0;
            if (!$s) continue;
            $pre = array_fill(0, $a, [null, null]);
            $x = new Concat([new Slice($x, [...$pre, [$n - $s, $n]]), new Slice($x, [...$pre, [0, $n - $s]])], $a);
        }
        parent::__construct($x instanceof Expression ? $x : new \Skein\Tensor($x));
    }
}
