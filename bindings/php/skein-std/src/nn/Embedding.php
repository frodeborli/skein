<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/** torch.nn.Embedding: the rows of weight [num, dim] (normal(0, 1), from $rng) at integer ids */
final class Embedding extends Layer
{
    public Tensor|Expression $weight;

    public function __construct(int $num, int $dim, ?Rng $rng = null)
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        $this->weight = init\normal([$num, $dim], $rng);
    }

    public function __invoke(Tensor|Expression $ids): Expression
    {
        return embedding($ids, $this->weight);
    }
}
