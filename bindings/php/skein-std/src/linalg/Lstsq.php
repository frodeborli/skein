<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{Expression, Reshape};
use function Skein\linalg\internal\mm;

/** the least-squares solution of a x = b of the smallest norm (rank deficiency allowed): pinv(a) b; b [..., m, k] or [..., m] */
final class Lstsq extends Expression
{
    public function __construct(Tensor|Expression $a, Tensor|Expression $b, ?float $rcond = null)
    {
        $vec = $b->ndim === $a->ndim - 1;
        $x = mm(new Pinv($a, $rcond), $vec ? new Reshape($b, [...$b->shape->toArray(), 1]) : $b);
        parent::__construct($vec ? new Reshape($x, array_slice($x->shape->toArray(), 0, -1)) : $x);
    }
}
