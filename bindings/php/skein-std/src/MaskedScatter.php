<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};
use function Skein\internal\{known_now, static_shape};

/**
 * torch.masked_scatter, and x[mask] = v (Expressions are immutable: this is the new value): $x with its elements where $mask is true (the mask
 * broadcast to $x's shape) replaced, in row-major order, by the elements of $source in its row-major order. The result has $x's shape, so it
 * needs no size and runs inside any graph. A source with fewer elements than the mask selects: with the mask known now (no Input, Parameter,
 * random draw or callback under it), a ValueError (torch's); in a graph, the selected positions past the source's last element keep $x's
 * values. x[mask] = s for a scalar s is new Where($mask, s, $x). Gradients: $x's at the positions not selected, $source's at the elements
 * written (torch's).
 */
final class MaskedScatter extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $mask, Tensor|Expression $source)
    {
        if ($mask->dtype !== DType::Bool) throw new \TypeError('MaskedScatter: the mask must be Bool, ' . $mask->dtype?->name . ' given');
        $shape = static_shape($x, 'MaskedScatter');
        $len = (int)array_product($shape);
        $ns = (int)array_product(static_shape($source, 'MaskedScatter'));
        $m = new Reshape($mask->shape->toArray() === $shape ? $mask : new BroadcastTo($mask, $shape), [$len]);
        $rank = new Cumsum(new Cast($m, internal\count_dtype($len))) - 1.0;   /* (exact in floats; ggml's integers are Float32) */
        if (known_now($mask)) {
            $c = (int)(new Sum(new Cast($m, internal\count_dtype($len))))->compute()->toArray();
            if ($c > $ns) throw new \ValueError("MaskedScatter: the mask selects $c elements, the source has $ns");
        }
        if ($ns === 0 || $len === 0) { parent::__construct($x + 0); return; }
        $write = new LogicalAnd($m, new Less($rank, (float)$ns));
        $src = new Take(new Reshape($source, [$ns]), new Cast(new Clamp($rank, 0.0, (float)($ns - 1)), DType::Int64));
        parent::__construct(new Reshape(new Where($write, new Cast($src, $x->dtype), new Reshape($x, [$len])), $shape));
    }
}
