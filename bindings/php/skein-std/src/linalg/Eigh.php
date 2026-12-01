<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{CustomVjp, Expression, Reshape};
use function Skein\linalg\internal\{eigh_jacobi, inverse_gaps, mm, square};

/**
 * The eigenvalues (ascending [..., n]: the object) and ->eigenvectors ([..., n, n], columns) of the symmetric part of a, by Jacobi rotations.
 * The gradient is the analytic one (of distinct eigenvalues), as JAX's.
 */
final class Eigh extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'eigenvalues';

    /** the eigenvalues, ascending (this object) */
    public readonly Expression $eigenvalues;
    /** the eigenvectors, as columns */
    public readonly Expression $eigenvectors;

    public function __construct(Tensor|Expression $a)
    {
        square($a, 'Eigh');
        $r = new CustomVjp(static fn(array $x) => eigh_jacobi(($x['a'] + new MatrixTranspose($x['a'])) * 0.5), static function (array $x, array $out, array $ct) {
            [$w, $v] = $out;
            [$gw, $gv] = $ct;
            $n = $w->shape[$w->ndim - 1];
            $vT = new MatrixTranspose($v);
            $inner = new Eye($n, $w->dtype) * new Reshape($gw, [...$gw->shape->toArray(), 1]) + inverse_gaps($w) * mm($vT, $gv);
            $g = mm(mm($v, $inner), $vT);
            return ['a' => ($g + new MatrixTranspose($g)) * 0.5];
        }, ['a' => $a]);
        parent::__construct($r);
        unset($this->eigenvalues);   /* (itself: ItselfAs) */
        $this->eigenvectors = $r->results[1];
    }
}
