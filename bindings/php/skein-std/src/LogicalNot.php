<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** not x, of any dtype (nonzero is true), as Bool: x as a Bool, compared with false */
final class LogicalNot extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Cast(null, DType::Bool), new Equal(null, false));
    }
}
