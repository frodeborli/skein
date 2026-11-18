<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** $x with the elements above the $diagonal-th diagonal of the last two axes set to zero (numpy.tril) */
final class Tril extends Expression
{
    public function __construct(Tensor|Expression $x, int $diagonal = 0)
    {
        [$n, $m] = array_slice($x->shape->toArray(), -2);
        parent::__construct(new Where(new TrilMask($n, $m, $diagonal), $x, 0));
    }
}
