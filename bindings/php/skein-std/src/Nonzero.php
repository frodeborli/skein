<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};
use function Skein\internal\{compact, result_size, static_shape};

/**
 * torch.nonzero: the indices of the nonzero (true, NaN included) elements of $x, in row-major order, as rows of Int64 [n, ndim]. How many there
 * are depends on the values (README-PHP.md, "Results whose size depends on the values"):
 * - without $size, $x must be known now (no Input, Parameter, random draw or callback under it): the elements are counted when this is built
 *   and n is that count, the exact result as torch's. Otherwise a ValueError asks for $size.
 * - with $size (a bound, as jax.numpy.nonzero's size=), n = $size: the first $size indices, the rows after the count filled with $fill. ->count
 *   is the number of nonzero elements (Int64, 0-d), which may exceed $size: then the indices past $size are not in the result.
 * The object is the indices. Not differentiable (integers).
 */
final class Nonzero extends Expression
{
    use ItselfAs;
    const ITSELF = 'indices';

    /** the indices (this object) */
    public readonly Expression $indices;
    /** how many elements are nonzero (Int64, 0-d) */
    public readonly Expression $count;

    public function __construct(Tensor|Expression $x, ?int $size = null, int $fill = 0)
    {
        $shape = static_shape($x, 'Nonzero');
        $len = (int)array_product($shape);
        $m = new Reshape($x->dtype === DType::Bool ? $x : new NotEqual($x, 0), [$len]);
        $n = result_size($size, $x, new Sum(new Cast($m, internal\count_dtype($len))), 'Nonzero');
        [$pos, $count, $valid] = compact($m, $n);
        $nd = count($shape);
        if ($nd === 0 || $len === 0) $idx = new Full([$n, $nd], $nd ? $fill : 0, DType::Int64);
        else {
            /* each element's index, a table [L, ndim] (in count_dtype(): exact; ggml's integers are Float32), read at the positions */
            $dt = internal\count_dtype(max($shape));
            $cols = [];
            foreach ($shape as $a => $d) $cols[] = new Reshape(new BroadcastTo(new Iota($nd, $a, $d, $dt), $shape), [$len]);
            $idx = new Cast(new Where(new Unsqueeze($valid, 1), new Take(new Stack($cols, 1), $pos), (float)$fill), DType::Int64);
        }
        parent::__construct($idx);
        unset($this->indices);   /* (itself: ItselfAs) */
        $this->count = $count;
    }
}
