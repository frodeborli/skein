<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** x where x > 0, $slope x elsewhere: torch's leaky_relu */
final class LeakyRelu extends Expression
{
    public function __construct(Tensor|Expression $x, float $slope = 0.01)
    {
        parent::__construct(new Where(new Less(0.0, $x), $x, $x * $slope));
    }
}
