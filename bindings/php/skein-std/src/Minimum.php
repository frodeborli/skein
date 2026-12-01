<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** the smaller of a and b, element by element: -max(-a, -b) */
final class Minimum extends Expression
{
    public function __construct(Tensor|Expression|int|float $a, Tensor|Expression|int|float $b)
    {
        $neg = static fn($v) => is_int($v) || is_float($v) ? -$v : new Neg($v);   // (a PHP number stays one: Neg of it would be a Float64 value, not a weak one)
        parent::__construct(new Neg(new Maximum($neg($a), $neg($b))));
    }
}
