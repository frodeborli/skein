<?php
/**
 * Block-quantised weights: the loaders that bring the layouts of real checkpoints into the operands of the named operation matmul_nbits() ("x @ W^T with W stored as
 * 4-bit integers and a scale (and zero point) per block of 32 or more input features"):
 *
 *   B       UInt4  [N, K]        unsigned nibbles, two to a byte, the first in the low nibble (the bytes of a checkpoint's packed integers, viewed in place)
 *   scales         [N, K/block]  in the compute dtype
 *   zeros   UInt4  [N, K/block]  optional (absent: 8)
 *   value = (nibble - zero) * scale
 *
 * matmul_nbits() takes exactly these bytes, the layout of ONNX's MatMulNBits (B as [N, K/block, block/2] UInt8, zero points as [N, K/block/2] UInt8), which is why the fused kernel needs no copy.
 */

namespace Skein;

use Buffers\{Buffer, DType, Tensor};

/** the dense weight [N, K] of a block-quantised one (see the operands above), in $dtype */
function dequantize_nbits(Tensor|Expression $b, Tensor|Expression $scales, Tensor|Expression|null $zeros, int $n, int $k, int $blockSize, DType $dtype = DType::Float32): Expression
{
    $nb = intdiv($k, $blockSize);
    $q = reshape(cast($b, DType::Float32), [$n, $nb, $blockSize]);
    $z = $zeros === null ? 8.0 : reshape(cast($zeros, DType::Float32), [$n, $nb, 1]);
    return cast(reshape(($q - $z) * reshape(cast($scales, DType::Float32), [$n, $nb, 1]), [$n, $k]), $dtype);
}

/**
 * Zero points of the compressed-tensors "pack-quantized" format (Int32 [N/8, K/block]: eight rows to an integer, row 8i + r in nibble r) as the UInt4 [N, K/block] of matmul_nbits().
 * The unsigned nibbles of both formats carry the same offset (+8), which cancels in value = (q - zero) * scale. Computed once, into a read-only buffer.
 */
function repack_zero_points(Tensor $packed, int $n, int $blocks): Tensor
{
    $nibbles = [];
    for ($r = 0; $r < 8; $r++) {
        $nibbles[] = reshape(remainder(floor_divide($packed, 16 ** $r), 16), [intdiv($n, 8), 1, $blocks]);
    }
    $u = reshape(concat($nibbles, 1), [$n * $blocks / 2, 2]);                                // row-major nibbles, two to a byte
    $bytes = cast(reshape(slice($u, [[null, null], [0, 1]]), [intdiv($n * $blocks, 2)]) + reshape(slice($u, [[null, null], [1, 2]]), [intdiv($n * $blocks, 2)]) * 16, DType::UInt8);
    // on the reference backend: a few MB, once per layer; a GPU backend would make a session for each (405 sessions, two minutes, for a 27B)
    $bytes = (new \Skein\Graph(['b' => contiguous($bytes)]))->withBackend('reference')->compute([])[0];
    return Buffer::fromString($bytes->buffer->toString(), false)->view(DType::UInt4, [$n, $blocks]);
}
