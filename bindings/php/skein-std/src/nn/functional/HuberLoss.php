<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Abs, Expression, Minimum};
use function Skein\nn\internal\reduce_loss;

/** 0.5 d^2 where |d| < delta, delta (|d| - 0.5 delta) beyond (d = input - target): F.huber_loss (smooth_l1_loss is huber_loss / delta) */
final class HuberLoss extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean', float $delta = 1.0)
    {
        $d = new Abs($input - $target);
        $q = new Minimum($d, $delta);   /* (the quadratic part; the rest is linear: 0.5 q^2 + delta (d - q)) */
        parent::__construct(reduce_loss($q * $q * 0.5 + ($d - $q) * $delta, $reduction));
    }
}
