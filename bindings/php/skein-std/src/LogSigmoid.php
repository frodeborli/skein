<?php
namespace Skein;

use Buffers\Tensor;

/** log(sigmoid(x)) = -softplus(-x), without the overflow of exp(-x) */
final class LogSigmoid extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(-new Softplus(-$x));
    }
}
