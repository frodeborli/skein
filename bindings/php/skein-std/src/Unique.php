<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};
use function Skein\internal\{compact, known_now, result_size, static_shape};

/**
 * torch.unique over all elements (dim=None, sorted=True): the distinct values of $x, ascending (NaN after every number, and each NaN distinct,
 * as torch's). Its results: ->values (this object, 1-d), ->inverse (Int64, $x's shape: where each element's value is in ->values: torch's
 * return_inverse), ->counts (Int64, as ->values: how often each occurs: return_counts) and ->count (Int64, 0-d: how many distinct values). How
 * many there are depends on the values (README-PHP.md, "Results whose size depends on the values"): without $size, $x must be known now (no
 * Input, Parameter, random draw or callback under it) and the results have exactly as many elements; with $size (a bound) they have $size, the
 * values after ->count are $fill and their counts 0, and ->count may exceed $size (then the larger values are not in the result, and
 * ->inverse of their elements is $size or more). torch has no gradient for unique; here ->values passes it to the first of each value's
 * elements (a stable sort's first).
 */
final class Unique extends Expression
{
    use ItselfAs;
    const ITSELF = 'values';

    /** the distinct values, ascending (this object) */
    public readonly Expression $values;
    /** for each element of $x, the index of its value in ->values (Int64, $x's shape) */
    public readonly Expression $inverse;
    /** how many elements have each value (Int64) */
    public readonly Expression $counts;
    /** how many distinct values there are (Int64, 0-d) */
    public readonly Expression $count;

    public function __construct(Tensor|Expression $x, ?int $size = null, int|float|bool $fill = 0)
    {
        $shape = static_shape($x, 'Unique');
        $len = (int)array_product($shape);
        if ($size === null && $x instanceof Expression && known_now($x)) $x = $x->compute();   /* (computed once: counted, then read) */
        $flat = new Reshape($x, [$len]);
        $bool = $x->dtype === DType::Bool;
        $sorted = new Sort($bool ? new Cast($flat, DType::Int8) : $flat);
        $s = $bool ? new Cast($sorted, DType::Bool) : $sorted;
        $first = $len === 0 ? new Full([0], false, DType::Bool)
            : ($len === 1 ? new Full([1], true, DType::Bool)
            : new Concat([new Full([1], true, DType::Bool), new NotEqual(new Slice($sorted, [[1, $len]]), new Slice($sorted, [[0, $len - 1]]))], 0));
        $n = result_size($size, $x, new Sum(new Cast($first, internal\count_dtype($len))), 'Unique');
        [$pos, $count, $valid, $group] = compact($first, $n);
        $v = $len ? new Take($s, $pos) : new Full([$n], $fill, $x->dtype);
        parent::__construct($size === null ? $v : new Where($valid, $v, $fill));
        unset($this->values);   /* (itself: ItselfAs) */
        $this->count = $count;
        $gdt = $group->dtype;   /* (internal\compact(): counted in floats, exact; cast at the end) */
        $this->inverse = $len ? new Reshape(new Cast(new ScatterMax(new Full([$len], 0.0, $gdt), $sorted->indices, $group), DType::Int64), $shape) : new Full($shape, 0, DType::Int64);
        $this->counts = $len ? new Cast(new Slice(new ScatterAdd(new Full([$n + 1], 0.0, $gdt), new Cast(new Where(new Less($group, (float)$n), $group, (float)$n), DType::Int64), new Full([$len], 1.0, $gdt)), [[0, $n]]), DType::Int64)
            : new Full([$n], 0, DType::Int64);
    }
}
