<?php
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, MatMul, PermuteDims};

/** x W^T (+ b), an affine map: torch.nn.functional.linear (the layer is Skein\nn\Linear, its starting values init\linear_weights()) */
final class Affine extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null)
    {
        $y = new MatMul($x, new PermuteDims($weight, [1, 0]));
        parent::__construct($bias === null ? $y : $y + $bias);
    }
}
