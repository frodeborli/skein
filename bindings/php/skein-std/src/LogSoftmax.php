<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** log(softmax(x)) along $axis, as s - log(sum(exp(s))) with s = x - max(x): no overflow, and no log of a rounded-to-zero probability */
final class LogSoftmax extends Expression
{
    public function __construct(Tensor|Expression $x, int $axis = -1)
    {
        $s = $x - new Max($x, $axis, true);
        parent::__construct($s - new Log(new Sum(new Exp($s), $axis, true)));
    }
}
