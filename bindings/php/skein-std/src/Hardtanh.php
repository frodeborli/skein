<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch's hardtanh: x clamped to [$min, $max] */
final class Hardtanh extends Expression
{
    public function __construct(Tensor|Expression $x, float $min = -1.0, float $max = 1.0)
    {
        parent::__construct(new Clamp($x, $min, $max));
    }
}
