<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{CustomVjp, Expression, Reshape};
use function Skein\linalg\internal\{det_lu, mm, products_of_others, square};

/**
 * The determinant, from LU. Its gradient is the transposed adjugate (the cofactors), from the SVD: U diag(prod_{j != i} s_j) V^T det(U) det(V),
 * which is right for a singular matrix as well (through LU, a zero pivot before the last one gives a wrong derivative)
 */
final class Det extends Expression
{
    public function __construct(Tensor|Expression $a)
    {
        square($a, 'Det');
        parent::__construct(new CustomVjp(static fn(array $x) => det_lu($x['a']), static function (array $x, Expression $d, Expression $g) {
            $svd = new Svd($x['a'], false);
            $sign = det_lu($svd->u) * det_lu($svd->vh);   /* (+-1: of orthogonal matrices) */
            $o = products_of_others($svd->s);
            $cof = mm($svd->u * new Reshape($o, [...array_slice($o->shape->toArray(), 0, -1), 1, $o->shape[$o->ndim - 1]]), $svd->vh);
            $k = new Reshape($g * $sign, [...$g->shape->toArray(), 1, 1]);
            return ['a' => $cof * $k];
        }, ['a' => $a]));
    }
}
