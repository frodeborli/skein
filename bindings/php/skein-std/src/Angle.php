<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/**
 * torch.angle: the argument of a complex x, atan2(im, re) in (-pi, pi], in the component dtype; of a real x, pi where it is negative, else 0
 * (NaN stays NaN). The gradient is torch's (a real x: 0)
 */
final class Angle extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        if (internal\is_complex($x)) { parent::__construct(new Atan2(new Imag($x), new Real($x))); return; }
        $f = in_array($x->dtype->name, ['Float64', 'Float32', 'Float16', 'BFloat16'], true) ? $x : new Cast($x, \Buffers\DType::Float32);
        parent::__construct(new Where(new IsNan($f), $f, new Where(new Less($f, 0), new Full([], M_PI, $f->dtype), new Full([], 0.0, $f->dtype))));   /* (in x's dtype: two scalars alone are Float64) */
    }
}
