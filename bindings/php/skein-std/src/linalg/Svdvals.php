<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\Expression;

/** the singular values alone, descending */
final class Svdvals extends Expression
{
    public function __construct(Tensor|Expression $a)
    {
        parent::__construct((new Svd($a, false))->s);
    }
}
