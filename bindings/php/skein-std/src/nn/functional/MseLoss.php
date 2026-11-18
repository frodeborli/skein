<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\nn\internal\reduce_loss;

/** (input - target)^2: F.mse_loss (every loss takes input, then target, as PyTorch's; $reduction 'mean', 'sum' or 'none') */
final class MseLoss extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean')
    {
        $d = $input - $target;
        parent::__construct(reduce_loss($d * $d, $reduction));
    }
}
