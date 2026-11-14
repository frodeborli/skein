<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;
use function Skein\{attention, permute_dims, reshape, slice};

/**
 * torch.nn.MultiheadAttention, batch first: query, key, value [B, T, E] (key and value default to the query: self-attention). Weights as PyTorch names
 * them: in_proj_weight [3E, E] (xavier_uniform), in_proj_bias [3E] (zeros), out_proj (a Linear, its bias zeros). Returns the output [B, T, E] only.
 * $masked: which keys each query may NOT look at, PyTorch's boolean attn_mask (Bool [T, S] or [B, 1, T, S], true: masked). PyTorch's key_padding_mask [B, S]
 * (true: a padding key) is reshape($padding, [B, 1, 1, S]) broadcast to [B, 1, T, S], or-ed with an attn_mask: Skein\logical_or().
 */
final class MultiheadAttention extends Layer
{
    public Tensor|Expression $in_proj_weight, $in_proj_bias;
    public Linear $out_proj;

    public function __construct(public readonly int $dim, public readonly int $heads, ?Rng $rng = null, public readonly bool $causal = false)
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        $this->in_proj_weight = init\xavier_uniform([3 * $dim, $dim], $rng);
        $this->in_proj_bias = init\constant([3 * $dim], 0.0);
        $this->out_proj = new Linear($dim, $dim, $rng);
        $this->out_proj->bias = init\constant([$dim], 0.0);
    }

    public function __invoke(Tensor|Expression $q, Tensor|Expression|null $k = null, Tensor|Expression|null $v = null, Tensor|Expression|null $masked = null): Expression
    {
        [$b, $t] = $q->shape->toArray();
        $d = $this->dim;
        $hd = intdiv($d, $this->heads);
        $proj = function (Tensor|Expression $x, int $i) use ($b, $d, $hd) {   // the i-th of the three projections, as [B, heads, T, hd]
            $w = slice($this->in_proj_weight, [[$i * $d, ($i + 1) * $d]]);
            $bias = slice($this->in_proj_bias, [[$i * $d, ($i + 1) * $d]]);
            return permute_dims(reshape(linear($x, $w, $bias), [$b, $x->shape[1], $this->heads, $hd]), [0, 2, 1, 3]);
        };
        $a = attention($proj($q, 0), $proj($k ?? $q, 1), $proj($v ?? $k ?? $q, 2), $masked, null, $this->causal);
        return ($this->out_proj)(reshape(permute_dims($a, [0, 2, 1, 3]), [$b, $t, $d]));
    }
}
