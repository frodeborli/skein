<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Log, Maximum};
use function Skein\nn\internal\reduce_loss;

/** F.binary_cross_entropy of probabilities $input and targets in [0, 1]: -(t log p + (1 - t) log(1 - p)), each log at least -100 as PyTorch's
 * (logits: BinaryCrossEntropyWithLogits, the stable one) */
final class BinaryCrossEntropy extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean')
    {
        $lp = new Maximum(new Log($input), -100.0);
        $lq = new Maximum(new Log(1.0 - $input), -100.0);
        parent::__construct(reduce_loss(-($target * $lp + (1.0 - $target) * $lq), $reduction));
    }
}
