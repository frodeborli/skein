<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Less, Log, Maximum, Sum, Where};
use function Skein\nn\internal\reduce_loss;

/**
 * sum q (log q - log p) of log-probabilities log p = $input and probabilities q = $target: F.kl_div(input, target); 'batchmean' divides the sum by
 * the first dimension (what torch recommends); q = 0 contributes 0
 */
final class KlDiv extends Expression
{
    public function __construct(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'batchmean')
    {
        $l = new Where(new Less(0.0, $target), $target * (new Log(new Maximum($target, 1e-38)) - $input), 0.0);
        parent::__construct($reduction === 'batchmean' ? new Sum($l) / (float)$input->shape->toArray()[0] : reduce_loss($l, $reduction));
    }
}
