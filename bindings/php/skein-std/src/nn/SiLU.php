<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.SiLU: x sigmoid(x) */
final class SiLU extends Layer
{
    public function __invoke(Tensor|Expression $x): Expression
    {
        return \Skein\silu($x);
    }
}
