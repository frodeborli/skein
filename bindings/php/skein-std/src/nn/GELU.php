<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.GELU: 0.5 x (1 + erf(x / sqrt 2)); $approximate: the tanh form */
final class GELU extends Module
{
    public function __construct(public readonly bool $approximate = false)
    {
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return \Skein\gelu($x, $this->approximate);
    }
}
