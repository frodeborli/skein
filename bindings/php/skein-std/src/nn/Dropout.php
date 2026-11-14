<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/** torch.nn.Dropout: in training each value kept with probability 1 - p and scaled by 1 / (1 - p), the mask from $rng (one Rng for a model's layers); not training: x */
final class Dropout extends Module
{
    public function __construct(public readonly float $p, public Rng $rng)
    {
    }

    public function __invoke(Tensor|Expression $x): Tensor|Expression
    {
        return dropout($x, $this->p, $this->rng, $this->training);
    }
}
