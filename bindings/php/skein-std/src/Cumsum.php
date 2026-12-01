<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;
use function Skein\internal\scan_shifted;

/** the running sum along $axis: log2(n) steps of x + (x shifted by 1, 2, 4 ...); the gradient follows from the steps */
final class Cumsum extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = 0)
    {
        parent::__construct(scan_shifted(static fn($a, $b) => $a + $b, $x, $axis));
    }
}
