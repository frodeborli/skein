<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Abs, Exp, Expression, Log1p, Maximum};
use function Skein\nn\internal\reduce_loss;

/**
 * -(y log sigmoid(x) + (1 - y) log(1 - sigmoid(x))) of logits x = $input and labels y = $target, as max(x, 0) - x y + log(1 + exp(-|x|)) (stable
 * for large |x|): F.binary_cross_entropy_with_logits
 */
final class BinaryCrossEntropyWithLogits extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean')
    {
        parent::__construct(reduce_loss(new Maximum($input, 0.0) - $input * $target + new Log1p(new Exp(-new Abs($input))), $reduction));
    }
}
