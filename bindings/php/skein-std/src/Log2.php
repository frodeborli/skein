<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** log(x) / log(2) */
final class Log2 extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Log($x) * M_LOG2E);
    }
}
