<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Attention, Expression, Parameter, Permute, Reshape, Slice};
use Skein\train\Rng;

/**
 * torch.nn.MultiheadAttention, batch first, built on $query [B, T, E] (its shape known) and $key, $value (default the query: self-attention). Parameters
 * as PyTorch names them: in_proj_weight [3E, E] (xavier_uniform), in_proj_bias [3E] (zeros), out_proj (a Linear on the attention, its bias zeros).
 * The layer is the output [B, T, E]. $masked: which keys each query may NOT look at, PyTorch's boolean attn_mask (Bool [T, S] or [B, 1, T, S], true:
 * masked). PyTorch's key_padding_mask [B, S] (true: a padding key) is reshape($padding, [B, 1, 1, S]) broadcast to [B, 1, T, S], or-ed with an
 * attn_mask: Skein\LogicalOr.
 */
final class MultiheadAttention extends Expression
{
    public readonly Parameter $in_proj_weight, $in_proj_bias;
    public readonly Linear $out_proj;

    public function __construct(public readonly int $dim, public readonly int $heads, Expression $query, ?Expression $key = null, ?Expression $value = null,
        Tensor|Expression|null $masked = null, public readonly bool $causal = false, ?Rng $rng = null, ?string $name = null)
    {
        $n = static fn(string $p) => $name === null ? null : "$name.$p";
        $this->in_proj_weight = new Parameter(init\xavier_uniform([3 * $dim, $dim], $rng), $n('in_proj_weight'));
        $this->in_proj_bias = new Parameter(init\constant([3 * $dim], 0.0), $n('in_proj_bias'));
        [$b, $t] = $query->shape->toArray();
        $d = $dim;
        $hd = intdiv($d, $heads);
        $proj = function (Expression $x, int $i) use ($b, $d, $hd, $heads) {   // the i-th of the three projections, as [B, heads, T, hd]
            $w = new Slice($this->in_proj_weight, [[$i * $d, ($i + 1) * $d]]);
            $bias = new Slice($this->in_proj_bias, [[$i * $d, ($i + 1) * $d]]);
            return new Permute(new Reshape(new functional\Affine($x, $w, $bias), [$b, $x->shape[1], $heads, $hd]), [0, 2, 1, 3]);
        };
        $a = new Attention($proj($query, 0), $proj($key ?? $query, 1), $proj($value ?? $key ?? $query, 2), $masked, null, $causal);
        $this->out_proj = new Linear($dim, $dim, new Reshape(new Permute($a, [0, 2, 1, 3]), [$b, $t, $d]), rng: $rng, name: $n('out_proj'));
        $this->out_proj->bias->assign(init\constant([$dim], 0.0));
        parent::__construct($this->out_proj);
    }
}
