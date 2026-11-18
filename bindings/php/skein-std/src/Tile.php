<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch.tile: $x repeated $reps times along each axis ($reps shorter than the rank: 1 for the leading axes; longer: $x gets leading axes of 1) */
final class Tile extends Expression
{
    public function __construct(Tensor|Expression $x, array $reps)
    {
        $shape = $x->shape->toArray();
        $nd = max(count($shape), count($reps));
        $shape = [...array_fill(0, $nd - count($shape), 1), ...$shape];
        $reps = [...array_fill(0, $nd - count($reps), 1), ...array_values($reps)];
        foreach ($shape as $d) if (!is_int($d)) throw new \ValueError('Tile: the sizes of $x must be known');
        $split = $wide = $out = [];
        foreach ($shape as $k => $d) { array_push($split, 1, $d); array_push($wide, $reps[$k], $d); $out[] = $reps[$k] * $d; }
        parent::__construct(new Reshape(new BroadcastTo(new Reshape($x, $split), $wide), $out));
    }
}
