<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/**
 * The values sorted along $axis and their indices (Int64): the top k of the whole axis, so equal values keep their order (a stable sort). The
 * object is the sorted values.
 */
final class Sort extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'values';

    /** the sorted values (this object) */
    public readonly Expression $values;
    /** where each came from along $axis (Int64) */
    public readonly Expression $indices;

    public function __construct(Tensor|Expression $x, int $axis = -1, bool $descending = false)
    {
        $n = $x->shape[$axis < 0 ? $axis + $x->ndim : $axis];
        $top = new Topk($x, $n, $axis, $descending);
        parent::__construct($top);
        unset($this->values);   /* (itself: ItselfAs) */
        $this->indices = $top->indices;
    }
}
