<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** x / sqrt(sum(x^2) + eps) along $axis (the form of the FLA library: eps inside the root) */
final class L2Normalize extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1, float $eps = 1e-6)
    {
        parent::__construct($x * new Rsqrt(new Sum($x * $x, $axis, true) + $eps));
    }
}
