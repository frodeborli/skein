<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch.view_as_complex: a real tensor [..., 2] as a complex one: the last axis the real and the imaginary part (a copy, not a view) */
final class ViewAsComplex extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        $n = $x->ndim;
        if ($n < 1 || $x->shape[$n - 1] !== 2) throw new \ValueError('ViewAsComplex: the last axis must have 2 elements (the real and the imaginary part)');
        $part = fn(int $i) => new Reshape(new Slice($x, [...array_fill(0, $n - 1, [null, null]), [$i, $i + 1]]), array_slice($x->shape->toArray(), 0, -1));
        parent::__construct(new Complex($part(0), $part(1)));
    }
}
