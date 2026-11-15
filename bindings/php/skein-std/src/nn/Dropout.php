<?php
namespace Skein\nn;

use Skein\Expression;
use Skein\train\Rng;

/**
 * torch.nn.Dropout built on $input: in training (training()) each value kept with probability 1 - p and scaled by 1 / (1 - p), the mask from $rng
 * (default the library's: Skein\seed()); not training: the input
 */
final class Dropout extends Expression
{
    /** where its masks come from */
    public readonly Rng $rng;

    public function __construct(public readonly float $p, Expression $input, ?Rng $rng = null)
    {
        $this->rng = $rng ?? Rng::default();
        parent::__construct(\Skein\where(training(), dropout($input, $p, $this->rng), $input));
    }
}
