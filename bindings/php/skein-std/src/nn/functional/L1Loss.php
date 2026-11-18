<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Abs, Expression};
use function Skein\nn\internal\reduce_loss;

/** |input - target|: F.l1_loss */
final class L1Loss extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean')
    {
        parent::__construct(reduce_loss(new Abs($input - $target), $reduction));
    }
}
