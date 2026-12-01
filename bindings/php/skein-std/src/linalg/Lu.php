<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{Arange, Cast, Equal, Expression, Reshape};

/** a = P L U (torch.linalg.lu): the permutation matrix P (the object), ->l and ->u from LuFactor */
final class Lu extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'p';

    /** the permutation matrix (this object) */
    public readonly Expression $p;
    /** L, unit lower triangular */
    public readonly Expression $l;
    /** U, upper triangular */
    public readonly Expression $u;

    public function __construct(Tensor|Expression $a)
    {
        $f = new LuFactor($a);
        $n = $a->shape[$a->ndim - 1];
        $perm = new Reshape($f->perm, [...$f->perm->shape->toArray(), 1]);
        parent::__construct(new MatrixTranspose(new Cast(new Equal($perm, new Reshape(new Arange(0, $n, 1, DType::Int64), [1, $n])), $a->dtype)));
        unset($this->p);   /* (itself: ItselfAs) */
        $this->l = $f->l;
        $this->u = $f->u;
    }
}
