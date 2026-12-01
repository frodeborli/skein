<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Attention, Expression, Gelu, Maximum, Parameter, Permute, Reshape, Silu, Slice};
use Skein\train\Rng;

/**
 * A pre-norm transformer block (GPT-2's; the same operations as Skein\nn\functional\TransformerBlock) built on $input [B, T, D] (its shape known):
 * x + proj(attention(ln1(x))), then + fc2(act(fc1(ln2(...)))). Its layers ln1, attn (D -> 3D: q, k, v), proj, ln2, fc1 (D -> $hidden), fc2; with
 * $dropout > 0 dropout after the attention and the MLP in training (internal\training()), the masks from $rng. $masked: which keys each position may NOT
 * look at (true: masked, as PyTorch's attn_mask). $name: its Parameters' prefix (name: 'blocks.0': "blocks.0.ln1.weight", ...)
 */
final class TransformerBlock extends Expression
{
    public readonly LayerNorm $ln1, $ln2;
    public readonly Linear $attn, $proj, $fc1, $fc2;

    public function __construct(int $dim, public readonly int $heads, Expression $input, ?int $hidden = null, public readonly bool $causal = false, float $dropout = 0.0,
        public readonly string $activation = 'gelu_tanh', Tensor|Expression|null $masked = null, ?Rng $rng = null, ?string $name = null)
    {
        $rng ??= Rng::default();
        $n = static fn(string $p) => $name === null ? null : "$name.$p";
        $hidden ??= 4 * $dim;
        [$b, $t, $d] = $input->shape->toArray();
        $hd = intdiv($d, $heads);
        /* (the starting values drawn in functional\TransformerBlock's order of the old layer: ln1, attn, proj, ln2, fc1, fc2) */
        $this->ln1 = new LayerNorm($dim, $input, name: $n('ln1'));
        $this->attn = new Linear($dim, 3 * $dim, $this->ln1, rng: $rng, name: $n('attn'));
        $part = fn(int $k) => new Permute(new Reshape(new Slice($this->attn, [[null, null], [null, null], [$k * $d, ($k + 1) * $d]]), [$b, $t, $heads, $hd]), [0, 2, 1, 3]);
        $a = new Reshape(new Permute(new Attention($part(0), $part(1), $part(2), $masked, null, $causal), [0, 2, 1, 3]), [$b, $t, $d]);
        $this->proj = new Linear($dim, $dim, $a, rng: $rng, name: $n('proj'));
        $a = $dropout > 0 ? new functional\Dropout($this->proj, $dropout, $rng, internal\training()) : $this->proj;
        $x = $input + $a;
        $this->ln2 = new LayerNorm($dim, $x, name: $n('ln2'));
        $this->fc1 = new Linear($dim, $hidden, $this->ln2, rng: $rng, name: $n('fc1'));
        $h = match ($activation) {
            'gelu' => new Gelu($this->fc1), 'gelu_tanh' => new Gelu($this->fc1, true), 'silu' => new Silu($this->fc1), 'relu' => new Maximum($this->fc1, 0.0),
            default => throw new \ValueError("TransformerBlock: no activation '$activation'"),
        };
        $this->fc2 = new Linear($hidden, $dim, $h, rng: $rng, name: $n('fc2'));
        $m = $dropout > 0 ? new functional\Dropout($this->fc2, $dropout, $rng, internal\training()) : $this->fc2;
        parent::__construct($x + $m);
    }
}
