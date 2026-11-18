<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{BroadcastTo, Expression, Reshape, TakeAlongAxis};
use function Skein\linalg\internal\{broadcast_shape, square};

/** x with a x = b: b a matrix [..., n, k] or a batch of vectors [..., n] (b has one axis less than a), as torch.linalg.solve; from LU */
final class Solve extends Expression
{
    public function __construct(Tensor|Expression $a, Tensor|Expression $b)
    {
        $n = square($a, 'Solve');
        $vec = $b->ndim === $a->ndim - 1;
        if ($vec) $b = new Reshape($b, [...$b->shape->toArray(), 1]);
        $lu = new LuFactor($a);
        $batch = array_slice($lu->perm->shape->toArray(), 0, -1);
        $bb = new BroadcastTo($b, [...broadcast_shape($batch, array_slice($b->shape->toArray(), 0, -2)), $n, $b->shape[$b->ndim - 1]]);
        $pb = new TakeAlongAxis($bb, new BroadcastTo(new Reshape($lu->perm, [...$batch, $n, 1]), [...array_slice($bb->shape->toArray(), 0, -1), 1]), -2);   // b's rows in L U's order
        $x = new TriangularSolve($lu->u, new TriangularSolve($lu->l, $pb, lower: true, unitDiagonal: true), lower: false);
        parent::__construct($vec ? new Reshape($x, array_slice($x->shape->toArray(), 0, -1)) : $x);
    }
}
