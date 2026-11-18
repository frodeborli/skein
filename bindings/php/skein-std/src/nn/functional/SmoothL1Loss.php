<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Abs, Expression};
use function Skein\nn\internal\reduce_loss;

/** F.smooth_l1_loss: 0.5 d^2 / beta where |d| < beta, |d| - 0.5 beta beyond (d = input - target); beta 0: the L1 loss */
final class SmoothL1Loss extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean', float $beta = 1.0)
    {
        if ($beta < 0) throw new \ValueError('SmoothL1Loss: beta must not be negative');
        parent::__construct($beta == 0.0 ? reduce_loss(new Abs($input - $target), $reduction) : new HuberLoss($input, $target, $reduction, $beta) * (1.0 / $beta));
    }
}
