<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * The dense weight [N, K] of a block-quantised one, in $dtype: (nibble - zero) * scale, the operands of MatMulNbits (see quantized.php: B UInt4
 * [N, K], scales [N, K/block], zeros UInt4 [N, K/block] or null for 8)
 */
final class DequantizeNbits extends Expression
{
    public function __construct(Tensor|Expression $b, Tensor|Expression $scales, Tensor|Expression|null $zeros, int $n, int $k, int $blockSize, DType $dtype = DType::Float32)
    {
        $nb = intdiv($k, $blockSize);
        $q = new Reshape(new Cast($b, DType::Float32), [$n, $nb, $blockSize]);
        $z = $zeros === null ? 8.0 : new Reshape(new Cast($zeros, DType::Float32), [$n, $nb, 1]);
        $scale = new Reshape(new Cast($scales, DType::Float32), [$n, $nb, 1]);
        parent::__construct(new Cast(new Reshape(($q - $z) * $scale, [$n, $k]), $dtype));
    }
}
