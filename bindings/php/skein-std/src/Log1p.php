<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** log(1 + x), accurate for small x as long as x + 1 is: the primitives have no log1p */
final class Log1p extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct($x, new Add(null, 1.0), new Log(null));
    }
}
