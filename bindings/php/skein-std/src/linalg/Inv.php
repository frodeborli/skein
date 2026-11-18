<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{BroadcastTo, Expression};
use function Skein\linalg\internal\square;

/** the inverse (inf or NaN for a singular matrix): Solve with the identity */
final class Inv extends Expression
{
    public function __construct(Tensor|Expression $a)
    {
        $n = square($a, 'Inv');
        parent::__construct(new Solve($a, new BroadcastTo(new Eye($n, $a->dtype), $a->shape->toArray())));
    }
}
