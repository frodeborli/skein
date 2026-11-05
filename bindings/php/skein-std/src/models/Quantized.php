<?php
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use Skein\safetensors\Weights;
use function Skein\{cast, matmul_nbits, matmul_nbits_swiglu, repack_zero_points};

/**
 * Linear layers whose weights are stored block-quantised. Recognised layouts:
 *  - compressed-tensors "pack-quantized" 4 bit (what llm-compressor writes; AWQ and GPTQ checkpoints in this format): `<name>.weight_packed` Int32 [N, K/8], `.weight_scale` [N, K/group],
 *    `.weight_zero_point` Int32 [N/8, K/group] (absent for symmetric weights), `.weight_shape` Int64 [2].
 * Not recognised (no checkpoint to verify against here): AutoAWQ's GEMM layout (qweight [K, N/8] with the nibble order 0 2 4 6 1 3 5 7), GPTQ's qweight/qzeros/g_idx, 8-bit.
 */
final class Quantized
{
    /** @var array<string, array> */
    private static array $cache = [];

    public static function isQuantized(Weights $w, string $name): bool
    {
        return $w->has("$name.weight_packed");
    }

    /** @return array{Tensor, Tensor, ?Tensor, int, int, int} B (UInt4 [N, K]), scales, zero points (UInt4 [N, nb]), N, K, block */
    public static function operands(Weights $w, string $name, DType $dtype): array
    {
        $key = $w->path . '|' . $name . '|' . $dtype->name;
        if (isset(self::$cache[$key])) {
            return self::$cache[$key];
        }
        $packed = $w->get("$name.weight_packed");
        if ($packed->dtype !== DType::Int32) {
            throw new \RuntimeException("$name.weight_packed has the dtype {$packed->dtype->name}; only 4-bit weights packed into Int32 are supported");
        }
        $shape = $w->has("$name.weight_shape") ? $w->get("$name.weight_shape")->jsonSerialize() : [$w->shape("$name.weight_packed")[0], $w->shape("$name.weight_packed")[1] * 8];
        [$n, $k] = $shape;
        $scalesT = $w->get("$name.weight_scale");
        $nb = $scalesT->shape[1];
        $block = intdiv($k, $nb);
        if ($packed->shape[0] !== $n || $packed->shape[1] * 8 !== $k || $block * $nb !== $k || ($block & ($block - 1)) || $block < 16) {
            throw new \RuntimeException("$name: the shapes do not describe a 4-bit weight of [$n, $k] with a power of two block of at least 16");
        }
        // the packed integers are the nibbles of the weight, byte for byte (the first feature of eight in the low bits): a UInt4 view of the same mapped memory
        $b = $packed->buffer->view(DType::UInt4, [$n, $k]);
        $zeros = $w->has("$name.weight_zero_point")
            ? $w->derived("$name.weight_zero_point", 'nbits-zeros', intdiv($n * $nb, 2), fn() => repack_zero_points($w->get("$name.weight_zero_point"), $n, $nb)->buffer)->view(DType::UInt4, [$n, $nb])
            : null;
        return self::$cache[$key] = [$b, $w->converted("$name.weight_scale", $dtype), $zeros, $n, $k, $block];
    }

    /** silu(x Wg^T) * (x Wu^T) for the quantised weights $gate and $up as one composite (matmul_nbits_swiglu); null when they are not two 4-bit weights of the same shape and block */
    public static function swiglu(Weights $w, string $gate, string $up, Tensor|Expression $x, DType $dtype): ?Expression
    {
        if (!self::isQuantized($w, $gate) || !self::isQuantized($w, $up)) {
            return null;
        }
        $g = self::operands($w, $gate, $dtype);
        $u = self::operands($w, $up, $dtype);
        if ([$g[3], $g[4], $g[5]] !== [$u[3], $u[4], $u[5]] || ($g[2] === null) !== ($u[2] === null)) {
            return null;
        }
        return matmul_nbits_swiglu($x, array_slice($g, 0, 3), array_slice($u, 0, 3), $g[3], $g[4], $g[5]);
    }

    public static function linear(Weights $w, string $name, Tensor|Expression $x, DType $dtype): Expression
    {
        if (!self::isQuantized($w, $name)) {
            throw new \RuntimeException("No weight '$name.weight' or '$name.weight_packed'");
        }
        [$b, $scales, $zeros, $n, $k, $block] = self::operands($w, $name, $dtype);
        return matmul_nbits($x, $b, $scales, $zeros, $n, $k, $block);
    }
}
