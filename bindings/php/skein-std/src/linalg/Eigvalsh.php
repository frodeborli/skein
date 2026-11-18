<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\Expression;

/** the eigenvalues alone (ascending), of the symmetric part of a */
final class Eigvalsh extends Expression
{
    public function __construct(Tensor|Expression $a)
    {
        parent::__construct(new Eigh($a));
    }
}
