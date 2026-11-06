<?php
/**
 * Block-quantised weights: a named composite for "x @ W^T with W stored as 4-bit integers and a scale (and zero point) per block of 32 or more input features", and the loaders that bring
 * the layouts of real checkpoints into its operands:
 *
 *   B       UInt4  [N, K]        unsigned nibbles, two to a byte, the first in the low nibble (the bytes of a checkpoint's packed integers, viewed in place)
 *   scales         [N, K/block]  in the compute dtype
 *   zeros   UInt4  [N, K/block]  optional (absent: 8)
 *   value = (nibble - zero) * scale
 *
 * ONNX Runtime's MatMulNBits takes exactly these bytes (B as [N, K/block, block/2] UInt8, zero points as [N, K/block/2] UInt8), which is why the fused kernel needs no copy.
 */

namespace Skein;

use Buffers\{Buffer, DType, Tensor};

/**
 * x [.., K] times the transpose of a block-quantised weight of N rows, K columns: [.., N]. A named composite ("matmul_nbits"): backends that list it ($fused: onnxruntime) run
 * MatMulNBits, with the quantised weights in memory (they must be read-only UInt4 tensors, such as views of mapped files, and K/block must be even when there are zero points); every other
 * backend runs the decomposition, which dequantises to the dtype of $x and multiplies.
 */
function matmul_nbits(Tensor|Expression $x, Tensor|Expression $b, Tensor|Expression $scales, Tensor|Expression|null $zeros, int $n, int $k, int $blockSize = 32, bool $fused = true): Expression
{
    $shape = array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray());
    $shape[count($shape) - 1] = $n;
    $operands = [$x, $b, $scales];
    if ($zeros !== null) {
        $operands[] = $zeros;
    }
    return composite('matmul_nbits', $operands, ['N' => $n, 'K' => $k, 'bits' => 4, 'block_size' => $blockSize, 'zero_points' => $zeros !== null],
        [[$x->dtype ?? DType::Float32, $shape]], 'Skein\\matmul_nbits_decomposed', $fused ? ['onnxruntime'] : [])[0];
}

/** the decomposition of matmul_nbits(): dequantise, then an ordinary matrix product */
function matmul_nbits_decomposed(array $ops, array $attrs): array
{
    [$x, $b, $scales] = $ops;
    [$n, $k, $bs] = [$attrs['N'], $attrs['K'], $attrs['block_size']];
    $lead = $x->shape->toArray();
    array_pop($lead);
    $rows = 1;
    foreach ($lead as $d) $rows = is_int($d) && $rows !== null ? $rows * $d : null;
    if ($rows === 1) {
        /* one row (a decode step): sum over K of the dequantised weight times x, in Float32. As elementwise operations and a reduction a compiler
         * fuses it into one kernel that reads the 4-bit weight once (IREE: one matvec_like dispatch); the dequantised matrix and a product with
         * its transpose are a second pass over a Float16 copy of the weight */
        $nb = intdiv($k, $bs);
        $f = DType::Float32;
        $q = reshape(cast($b, $f), [$n, $nb, $bs]);
        $z = ($ops[3] ?? null) === null ? 8.0 : reshape(cast($ops[3], $f), [$n, $nb, 1]);
        $w = ($q - $z) * reshape(cast($scales, $f), [$n, $nb, 1]);
        $y = sum($w * reshape(cast($x, $f), [1, $nb, $bs]), [1, 2]);
        return [cast(reshape($y, [...$lead, $n]), $x->dtype ?? $f)];
    }
    $w = dequantize_nbits($b, $scales, $ops[3] ?? null, $n, $k, $bs, $x->dtype ?? DType::Float32);
    return [matmul($x, permute_dims($w, [1, 0]))];
}

/**
 * The gate and up projections of a SwiGLU MLP with block-quantised weights: silu(x Wg^T) * (x Wu^T), [.., N]. $gate and $up: [B, scales, zero points or null] of two weights of the
 * same shape (the operands of matmul_nbits()). A named composite ("matmul_nbits_swiglu"): the onnxruntime backend runs one CUDA kernel for a single row of Float16 (a decode step:
 * both products with MatMulNBits's arithmetic, then silu and the product rounded as the unfused graph rounds them), and MatMulNBits twice otherwise; every other backend runs the
 * decomposition.
 */
function matmul_nbits_swiglu(Tensor|Expression $x, array $gate, array $up, int $n, int $k, int $blockSize = 32): Expression
{
    if ((($gate[2] ?? null) === null) !== (($up[2] ?? null) === null)) {
        throw new \InvalidArgumentException('matmul_nbits_swiglu: zero points for both projections or for neither');
    }
    $shape = array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray());
    $shape[count($shape) - 1] = $n;
    $operands = [$x];
    foreach ([$gate, $up] as $p) {
        array_push($operands, $p[0], $p[1]);
        if (($p[2] ?? null) !== null) {
            $operands[] = $p[2];
        }
    }
    return composite('matmul_nbits_swiglu', $operands, ['N' => $n, 'K' => $k, 'bits' => 4, 'block_size' => $blockSize, 'zero_points' => ($gate[2] ?? null) !== null],
        [[$x->dtype ?? DType::Float32, $shape]], 'Skein\\matmul_nbits_swiglu_decomposed', ['onnxruntime'])[0];
}

/** the decomposition of matmul_nbits_swiglu(): silu of the one product times the other */
function matmul_nbits_swiglu_decomposed(array $ops, array $attrs): array
{
    $x = array_shift($ops);
    $per = $attrs['zero_points'] ? 3 : 2;
    [$g, $u] = [array_slice($ops, 0, $per), array_slice($ops, $per, $per)];
    return [silu(matmul_nbits_decomposed([$x, ...$g], $attrs)[0]) * matmul_nbits_decomposed([$x, ...$u], $attrs)[0]];
}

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
