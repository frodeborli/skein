<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

/** an upper-left to lower-right triangle of trues: true where column <= row + $diagonal (a causal mask of $n by $m) */
final class TrilMask extends Expression
{
    public function __construct(int $n, int $m, int $diagonal = 0)
    {
        parent::__construct(new Less(new Iota(2, 1, $m), new Iota(2, 0, $n) + ($diagonal + 1)));
    }
}
