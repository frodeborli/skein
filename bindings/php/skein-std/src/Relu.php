<?php
namespace Skein;

use Buffers\Tensor;

/** max(x, 0): torch's relu */
final class Relu extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Maximum(null, 0.0));
    }
}
