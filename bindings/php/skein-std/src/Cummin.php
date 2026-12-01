<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;
use function Skein\internal\scan_shifted;

/** the running minimum along $axis (as Cumsum, with Minimum) */
final class Cummin extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = 0)
    {
        parent::__construct(scan_shifted(static fn($a, $b) => new Minimum($a, $b), $x, $axis));
    }
}
