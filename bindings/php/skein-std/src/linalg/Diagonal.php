<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{Expression, Slice, Sum};

/** the diagonal of the last two axes, [..., min(n, m)]: the square part times the identity, summed over the rows */
final class Diagonal extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        [$n, $m] = array_slice($x->shape->toArray(), -2);
        $k = min($n, $m);
        $square = new Slice($x, [...array_fill(0, $x->ndim - 2, [null, null]), [0, $k], [0, $k]]);
        parent::__construct(new Sum($square * new Eye($k, $x->dtype), -1));
    }
}
