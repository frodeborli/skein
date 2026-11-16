<?php
namespace Skein;

use Buffers\Tensor;

/** 1 / sqrt(x) */
final class Rsqrt extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Sqrt(null), new Reciprocal(null));
    }
}
