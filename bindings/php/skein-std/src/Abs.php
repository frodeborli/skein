<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * the absolute value: max(x, -x) (Bool and unsigned integers are their own: -x wraps around there, and max(x, -x) would not be |x|); of a complex
 * x its magnitude, sqrt(re^2 + im^2) in the component dtype, scaled by the larger part (no overflow), its gradient at 0 is 0 (torch's)
 */
final class Abs extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        if (internal\is_complex($x)) { parent::__construct(internal\complex_abs($x)); return; }
        $unsigned = $x->dtype === DType::Bool || str_starts_with($x->dtype->name, 'UInt');
        parent::__construct($unsigned ? $x + 0 : new Maximum($x, new Neg($x)));
    }
}
