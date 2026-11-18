<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** x where x > 0, $alpha (exp(x) - 1) elsewhere: torch's elu (exp of min(x, 0): no overflow in the branch not taken) */
final class Elu extends Expression
{
    public function __construct(Tensor|Expression $x, float $alpha = 1.0)
    {
        parent::__construct(new Where(new Less(0.0, $x), $x, (new Exp(new Minimum($x, 0.0)) - 1.0) * $alpha));
    }
}
