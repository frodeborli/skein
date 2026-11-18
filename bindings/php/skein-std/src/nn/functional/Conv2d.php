<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Concat, Expression, MatMul, Pad, Reshape, Slice};

/** conv2d (torch.nn.functional.conv2d, groups 1): x [N, C, H, W], w [O, C, KH, KW] (+ b [O]); Conv1d's composition over the KH KW shifted views */
final class Conv2d extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1)
    {
        [$sh, $sw] = is_array($stride) ? $stride : [$stride, $stride];
        [$ph, $pw] = is_array($padding) ? $padding : [$padding, $padding];
        [$dh, $dw] = is_array($dilation) ? $dilation : [$dilation, $dilation];
        [$n, $c, $h, $wd] = $x->shape->toArray();
        [$o, $cw, $kh, $kw] = $weight->shape->toArray();
        if ($cw !== $c) throw new \ValueError("Conv2d: the weight has $cw input channels, x $c (groups other than 1: not here)");
        if ($ph || $pw) $x = new Pad($x, [[0, 0], [0, 0], [$ph, $ph], [$pw, $pw]]);
        $ho = intdiv($h + 2 * $ph - $dh * ($kh - 1) - 1, $sh) + 1;
        $wo = intdiv($wd + 2 * $pw - $dw * ($kw - 1) - 1, $sw) + 1;
        $cols = [];
        for ($i = 0; $i < $kh; $i++) for ($j = 0; $j < $kw; $j++) {
            $rows = [$i * $dh, $i * $dh + $sh * ($ho - 1) + 1, $sh];
            $columns = [$j * $dw, $j * $dw + $sw * ($wo - 1) + 1, $sw];
            $cols[] = new Reshape(new Slice($x, [[null, null], [null, null], $rows, $columns]), [$n, $c, 1, $ho * $wo]);
        }
        $col = new Reshape(new Concat($cols, 2), [$n, $c * $kh * $kw, $ho * $wo]);
        $y = new Reshape(new MatMul(new Reshape($weight, [$o, $c * $kh * $kw]), $col), [$n, $o, $ho, $wo]);
        parent::__construct($bias === null ? $y : $y + new Reshape($bias, [1, $o, 1, 1]));
    }
}
