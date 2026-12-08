<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch.view_as_real: a complex tensor as a real one of one more axis, [..., 2]: the real and the imaginary parts (a copy, not a view) */
final class ViewAsReal extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Stack([new Real($x), new Imag($x)], -1));
    }
}
