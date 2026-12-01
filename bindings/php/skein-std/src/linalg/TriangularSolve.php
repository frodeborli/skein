<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{Arange, Expression, Full, Scan};
use function Skein\linalg\internal\{broadcast_shape, mm, square, unit};

/**
 * x with a x = b (left) or x a = b, a triangular (only its triangle is read), b a matrix [..., n, k]: jax.lax.linalg.triangular_solve /
 * torch.linalg.solve_triangular. $transpose: with a^T; $unitDiagonal: a's diagonal taken as ones. Row by row (from the bottom when upper).
 */
final class TriangularSolve extends Expression
{
    public function __construct(Tensor|Expression $a, Tensor|Expression $b, bool $lower = true, bool $left = true, bool $transpose = false, bool $unitDiagonal = false)
    {
        $n = square($a, 'TriangularSolve');
        if ($b->ndim < 2) throw new \ValueError('TriangularSolve: b must be a matrix [..., n, k]');
        if ($transpose) { $a = new MatrixTranspose($a); $lower = !$lower; }
        if (!$left) {   /* x a = b is a^T x^T = b^T */
            parent::__construct(new MatrixTranspose(new TriangularSolve(new MatrixTranspose($a), new MatrixTranspose($b), !$lower, true, false, $unitDiagonal)));
            return;
        }
        if ($b->shape[$b->ndim - 2] !== $n) throw new \ValueError("TriangularSolve: b has " . $b->shape[$b->ndim - 2] . " rows, a $n");
        $dt = $a->dtype;
        $x0 = new Full([...broadcast_shape(array_slice($a->shape->toArray(), 0, -2), array_slice($b->shape->toArray(), 0, -2)), $n, $b->shape[$b->ndim - 1]], 0, $dt);
        $c = (new Scan(static function (array $c, callable $row) use ($n, $dt, $unitDiagonal) {
            $k = $row(new Arange(0, $n, 1, DType::Int64));
            $er = unit($n, $k, $dt, false);
            $ak = mm($er, $c['a']);                                                  // row k of a
            $t = mm($ak, $c['x']);                                                   // the solved rows' part (x's row k is still 0)
            $xk = mm($er, $c['b']) - $t;
            if (!$unitDiagonal) $xk = $xk / mm($ak, unit($n, $k, $dt, true));
            return [['a' => $c['a'], 'b' => $c['b'], 'x' => $c['x'] + unit($n, $k, $dt, true) * $xk], []];
        }, ['a' => $unitDiagonal ? $a : $a + 0, 'b' => $b + 0, 'x' => $x0], $n, reverse: !$lower))->carries;
        parent::__construct($c['x']);
    }
}
