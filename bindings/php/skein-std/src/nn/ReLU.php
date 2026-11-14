<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.ReLU: max(x, 0) */
final class ReLU extends Module
{
    public function __invoke(Tensor|Expression $x): Expression
    {
        return \Skein\relu($x);
    }
}
