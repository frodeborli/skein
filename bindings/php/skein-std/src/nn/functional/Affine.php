<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, MatMul, Permute};

/** x W^T (+ b), an affine map: torch.nn.functional.linear (the layer is Skein\nn\Linear, its starting values init\linear_weights()) */
final class Affine extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null)
    {
        $y = new MatMul($x, new Permute($weight, [1, 0]));
        parent::__construct($bias === null ? $y : $y + $bias);
    }
}
