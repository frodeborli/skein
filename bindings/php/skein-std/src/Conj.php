<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch.conj: the complex conjugate, re - i im (a real tensor is its own) */
final class Conj extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(internal\is_complex($x) ? new Complex(new Real($x), new Neg(new Imag($x))) : $x + 0);
    }
}
