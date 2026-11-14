<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/**
 * A pre-norm transformer block (GPT-2's; Skein\nn\transformer_block()): x [B, T, D] + proj(attention(ln1(x))), then + fc2(act(fc1(ln2(...)))). Children
 * ln1, attn (D -> 3D: q, k, v), proj, ln2, fc1 (D -> $hidden), fc2, and drop when $dropout > 0 (with $rng). $masked: which keys each position may NOT look at (true: masked, as PyTorch's attn_mask)
 */
final class TransformerBlock extends Layer
{
    public LayerNorm $ln1, $ln2;
    public Linear $attn, $proj, $fc1, $fc2;
    public ?Dropout $drop = null;

    public function __construct(int $dim, public readonly int $heads, ?Rng $rng = null, ?int $hidden = null, public readonly bool $causal = false, float $dropout = 0.0,
        public readonly string $activation = 'gelu_tanh')
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        $this->ln1 = new LayerNorm($dim);
        $this->attn = new Linear($dim, 3 * $dim, $rng);
        $this->proj = new Linear($dim, $dim, $rng);
        $this->ln2 = new LayerNorm($dim);
        $this->fc1 = new Linear($dim, $hidden ?? 4 * $dim, $rng);
        $this->fc2 = new Linear($hidden ?? 4 * $dim, $dim, $rng);
        if ($dropout > 0) $this->drop = new Dropout($dropout, $rng);
    }

    public function __invoke(Tensor|Expression $x, Tensor|Expression|null $masked = null): Expression
    {
        $drop = $this->drop && $this->training ? $this->drop : null;
        return transformer_block($x, $this->parameters(), $this->heads, $this->causal, $drop?->rng, $drop?->p ?? 0.0, $this->activation, $masked);
    }
}
