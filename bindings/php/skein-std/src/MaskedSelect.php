<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};
use function Skein\internal\{compact, known_now, result_size, static_shape};
use function Skein\linalg\internal\broadcast_shape;

/**
 * torch.masked_select, and x[mask] (an Expression indexed by a Bool tensor): the elements of $x where $mask is true, in row-major order, as a
 * 1-d result ($x and $mask broadcast together). How many there are depends on the mask (README-PHP.md, "Results whose size depends on the
 * values"): without $size the mask must be known now (no Input, Parameter, random draw or callback under it; $x may be anything) and the
 * result has exactly as many elements; with $size (a bound) it has $size, those after the count are $fill, and ->count (Int64, 0-d) says how
 * many are valid (it may exceed $size: then the elements past $size are not in the result). The gradient goes back to the selected elements of
 * $x (torch's).
 */
final class MaskedSelect extends Expression
{
    use ItselfAs;
    const ITSELF = 'values';

    /** the selected elements (this object) */
    public readonly Expression $values;
    /** how many elements the mask selects (Int64, 0-d) */
    public readonly Expression $count;

    public function __construct(Tensor|Expression $x, Tensor|Expression $mask, ?int $size = null, int|float|bool $fill = 0)
    {
        if ($mask->dtype !== DType::Bool) throw new \TypeError('MaskedSelect: the mask must be Bool, ' . $mask->dtype?->name . ' given');
        $shape = broadcast_shape(static_shape($x, 'MaskedSelect'), static_shape($mask, 'MaskedSelect'));
        $len = (int)array_product($shape);
        if ($size === null && $mask instanceof Expression && known_now($mask)) $mask = $mask->compute();   /* (computed once: counted, then read) */
        $m = new Reshape($mask->shape->toArray() === $shape ? $mask : new BroadcastTo($mask, $shape), [$len]);
        $n = result_size($size, $mask, new Sum(new Cast($m, internal\count_dtype($len))), 'MaskedSelect');
        [$pos, $count, $valid] = compact($m, $n);
        $xs = new Reshape($x->shape->toArray() === $shape ? $x : new BroadcastTo($x, $shape), [$len]);
        $v = $len ? new Take($xs, $pos) : new Full([$n], $fill, $x->dtype);
        parent::__construct($size === null ? $v : new Where($valid, $v, $fill));
        unset($this->values);   /* (itself: ItselfAs) */
        $this->count = $count;
    }
}
