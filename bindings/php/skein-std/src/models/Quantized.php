<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, MatMulNbits};
use Skein\safetensors\Weights;
use function Skein\repack_zero_points;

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

    /** @return array{Tensor|Expression, Tensor|Expression, Tensor|Expression|null, int, int, int} B (UInt4 [N, K]), scales, zero points (UInt4 [N, nb]), N, K, block */
    public static function operands(Weights $w, string $name, DType $dtype): array
    {
        $key = $w->path . '|' . $name . '|' . $dtype->name . '|' . $w->variant("$name.weight_packed") . $w->variant("$name.weight_scale") . $w->variant("$name.weight_zero_point");
        if (isset(self::$cache[$key])) {
            return self::$cache[$key];
        }
        $packed = $w->stored("$name.weight_packed");   // (reordered(): the file's parts, reordered below in the views the product reads)
        if ($packed->dtype !== DType::Int32) {
            throw new \RuntimeException("$name.weight_packed has the dtype {$packed->dtype->name}; only 4-bit weights packed into Int32 are supported");
        }
        $shape = $w->has("$name.weight_shape") ? $w->get("$name.weight_shape")->jsonSerialize() : [$w->shape("$name.weight_packed")[0], $w->shape("$name.weight_packed")[1] * 8];
        [$n, $k] = $shape;
        $nb = $w->shape("$name.weight_scale")[1];
        $block = intdiv($k, $nb);
        if ($packed->shape[0] !== $n || $packed->shape[1] * 8 !== $k || $block * $nb !== $k || ($block & ($block - 1)) || $block < 16) {
            throw new \RuntimeException("$name: the shapes do not describe a 4-bit weight of [$n, $k] with a power of two block of at least 16");
        }
        // an activation-order checkpoint (GPTQ desc_act) permutes the columns into groups; this product reads consecutive groups, so a real permutation would be silently wrong
        if ($w->has("$name.weight_g_idx")) {
            foreach ($w->get("$name.weight_g_idx")->jsonSerialize() as $i => $g) {
                if ($g !== intdiv($i, $block)) {
                    throw new \RuntimeException("$name: compressed-tensors with weight_g_idx (actorder group) is not supported yet");
                }
            }
        }
        // the packed integers are the nibbles of the weight, byte for byte (the first feature of eight in the low bits): a UInt4 view of the same mapped memory
        $b = $packed->buffer->view(DType::UInt4, [$n, $k]);
        $zeros = $w->has("$name.weight_zero_point")
            ? $w->derived("$name.weight_zero_point", 'nbits-zeros', intdiv($n * $nb, 2), fn() => repack_zero_points($w->stored("$name.weight_zero_point"), $n, $nb)->buffer, stored: true)->view(DType::UInt4, [$n, $nb])
            : null;
        // (ternary round 5) reordered() parts: reordered in the graph, in nibbles (a packed Int32 holds eight along the last axis of weight_packed
        // and along the first of weight_zero_point); libskein folds each into a weight of its own
        if ($r = $w->reorderOf("$name.weight_packed")) $b = Weights::reorder($b, $r[0], $r[0] === 1 ? 8 * $r[1] : $r[1], $r[2]);
        if ($zeros && ($r = $w->reorderOf("$name.weight_zero_point"))) $zeros = Weights::reorder($zeros, $r[0], $r[0] === 0 ? 8 * $r[1] : $r[1], $r[2]);
        return self::$cache[$key] = [$b, $w->converted("$name.weight_scale", $dtype), $zeros, $n, $k, $block];
    }

    public static function linear(Weights $w, string $name, Tensor|Expression $x, DType $dtype): Expression
    {
        if (!self::isQuantized($w, $name)) {
            throw new \RuntimeException("No weight '$name.weight' or '$name.weight_packed'");
        }
        [$b, $scales, $zeros, $n, $k, $block] = self::operands($w, $name, $dtype);
        return new MatMulNbits($x, $b, $scales, $zeros, $n, $k, $block);
    }
}
