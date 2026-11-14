<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.LayerNorm over the last axis: weight [D] (ones), bias [D] (zeros) */
final class LayerNorm extends Module
{
    public Tensor|Expression $weight, $bias;

    public function __construct(int $dim, public readonly float $eps = 1e-5)
    {
        $this->weight = init\constant([$dim], 1.0);
        $this->bias = init\constant([$dim], 0.0);
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return \Skein\layer_norm($x, $this->weight, $this->bias, $this->eps);
    }
}
