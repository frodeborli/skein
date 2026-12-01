<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{Abs, Expression, Log, Prod, Reshape, Sign, Sum};

/** the sign of the determinant (the object) and ->logabsdet, log |det| (sign 0 and -inf for a singular matrix), from LU */
final class Slogdet extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'sign';

    /** the sign of the determinant: -1, 0 or 1 (this object) */
    public readonly Expression $sign;
    /** log |det| */
    public readonly Expression $logabsdet;

    public function __construct(Tensor|Expression $a)
    {
        $lu = new LuFactor($a);
        $d = new Diagonal($lu->u);
        parent::__construct(new Reshape($lu->sign, array_slice($lu->sign->shape->toArray(), 0, -2)) * new Prod(new Sign($d), -1));
        unset($this->sign);   /* (itself: ItselfAs) */
        $this->logabsdet = new Sum(new Log(new Abs($d)), -1);
    }
}
