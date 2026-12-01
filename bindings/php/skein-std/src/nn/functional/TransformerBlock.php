<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Attention, Expression, LayerNorm, Permute, Reshape, Slice};
use Skein\train\Rng;

/**
 * A pre-norm transformer block (GPT-2's): x + proj(attention(ln1(x))), then + mlp(ln2(...)); x [B, T, D], $heads heads, causal. $p: ln1.weight,
 * ln1.bias, attn.weight [3D, D], attn.bias, proj.weight, proj.bias, ln2.weight, ln2.bias, fc1.*, fc2.* (Mlp). Dropout ($rng, $dropout) after the
 * attention and the MLP when training ($training: a bool, or a Bool Expression: the layers' Input 'training'). $masked: which keys each position
 * may NOT look at (Bool [T, T] or [B, 1, T, T], true: masked, PyTorch's boolean attn_mask; an encoder's padding), as Attention's.
 */
final class TransformerBlock extends Expression
{
    public function __construct(Tensor|Expression $x, array $p, int $heads, bool $causal = true, ?Rng $rng = null, float $dropout = 0.0, string $activation = 'gelu_tanh',
        Tensor|Expression|null $masked = null, bool|Expression $training = true)
    {
        [$b, $t, $d] = $x->shape->toArray();
        $hd = intdiv($d, $heads);
        $qkv = new Affine(new LayerNorm($x, $p['ln1.weight'], $p['ln1.bias'] ?? null), $p['attn.weight'], $p['attn.bias'] ?? null);
        $part = static fn(int $k) => new Permute(new Reshape(new Slice($qkv, [[null, null], [null, null], [$k * $d, ($k + 1) * $d]]), [$b, $t, $heads, $hd]), [0, 2, 1, 3]);
        $a = new Reshape(new Permute(new Attention($part(0), $part(1), $part(2), $masked, null, $causal), [0, 2, 1, 3]), [$b, $t, $d]);
        $a = new Affine($a, $p['proj.weight'], $p['proj.bias'] ?? null);
        if ($rng) $a = new Dropout($a, $dropout, $rng, $training);
        $x = $x + $a;
        $m = new Mlp(new LayerNorm($x, $p['ln2.weight'], $p['ln2.bias'] ?? null), $p, $activation);
        if ($rng) $m = new Dropout($m, $dropout, $rng, $training);
        parent::__construct($x + $m);
    }
}
