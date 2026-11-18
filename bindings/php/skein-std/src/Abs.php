<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** the absolute value: max(x, -x) (Bool and unsigned integers are their own: -x wraps around there, and max(x, -x) would not be |x|) */
final class Abs extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        $unsigned = $x->dtype === DType::Bool || str_starts_with($x->dtype->name, 'UInt');
        parent::__construct($unsigned ? $x + 0 : new Maximum($x, new Neg($x)));
    }
}
