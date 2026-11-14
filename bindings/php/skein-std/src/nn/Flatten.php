<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.Flatten: the axes from $start on as one ([N, C, H, W] -> [N, C H W]) */
final class Flatten extends Module
{
    public function __construct(public readonly int $start = 1)
    {
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        $s = $x->shape->toArray();
        return \Skein\reshape($x, [...array_slice($s, 0, $this->start), (int)array_product(array_slice($s, $this->start))]);
    }
}
