<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** one-hot vectors of $n classes on a new last axis (torch.nn.functional.one_hot; jax.nn.one_hot gives Float32): an index outside [0, n) gives zeros */
final class OneHot extends Expression
{
    public function __construct(Tensor|Expression $indices, int $n, DType $dtype = DType::Int64)
    {
        $column = new Reshape($indices, [...$indices->shape->toArray(), 1]);
        parent::__construct(new Cast(new Equal($column, new Arange(0, $n, 1, $indices->dtype)), $dtype));
    }
}
