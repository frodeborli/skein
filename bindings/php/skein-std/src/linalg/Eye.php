<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\DType;
use Skein\{Cast, Equal, Expression, Iota};

/** the identity matrix, $n by $m (default square): 1 where the row equals the column */
final class Eye extends Expression
{
    public function __construct(int $n, DType $dtype = DType::Float32, ?int $m = null)
    {
        parent::__construct(new Cast(new Equal(new Iota(2, 0, $n), new Iota(2, 1, $m ?? $n)), $dtype));
    }
}
