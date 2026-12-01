<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Maximum, Sqrt, Sum};

/** F.cosine_similarity along $axis: each operand divided by its norm (at least $eps), then the sum of their product (PyTorch's form; the operands
 * broadcast) */
final class CosineSimilarity extends Expression
{
    public function __construct(Tensor|Expression $x1, Tensor|Expression $x2, int $axis = 1, float $eps = 1e-8)
    {
        $unit = static fn($x) => $x / new Maximum(new Sqrt(new Sum($x * $x, $axis, true)), $eps);
        parent::__construct(new Sum($unit($x1) * $unit($x2), $axis));
    }
}
