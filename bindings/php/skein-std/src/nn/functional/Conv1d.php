<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Concat, Expression, MatMul, Pad, Reshape, Slice};

/**
 * conv1d (torch.nn.functional.conv1d, groups 1): x [N, C, L], w [O, C, K] (+ b [O]); stride, padding (zeros), dilation. Composed: the K shifted
 * views of x (strided slices) stacked into [N, C K, L'] and one product with w [O, C K].
 */
final class Conv1d extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, int $stride = 1, int $padding = 0, int $dilation = 1)
    {
        [$n, $c, $l] = $x->shape->toArray();
        [$o, $cw, $k] = $weight->shape->toArray();
        if ($cw !== $c) throw new \ValueError("Conv1d: the weight has $cw input channels, x $c (groups other than 1: not here)");
        if ($padding) $x = new Pad($x, [[0, 0], [0, 0], [$padding, $padding]]);
        $lo = intdiv($l + 2 * $padding - $dilation * ($k - 1) - 1, $stride) + 1;
        $cols = [];
        for ($i = 0; $i < $k; $i++) {
            $from = $i * $dilation;
            $cols[] = new Reshape(new Slice($x, [[null, null], [null, null], [$from, $from + $stride * ($lo - 1) + 1, $stride]]), [$n, $c, 1, $lo]);
        }
        $col = new Reshape(new Concat($cols, 2), [$n, $c * $k, $lo]);
        $y = new MatMul(new Reshape($weight, [$o, $c * $k]), $col);   // [N, O, L']
        parent::__construct($bias === null ? $y : $y + new Reshape($bias, [1, $o, 1]));
    }
}
