<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Flip, Pad, Permute, Reshape, Slice};

/**
 * conv_transpose2d (torch.nn.functional.conv_transpose2d, groups 1): x [N, Ci, H, W], weight [Ci, Co, KH, KW] (+ bias [Co]) to
 * [N, Co, (H - 1) sh - 2 ph + dh (KH - 1) + oph + 1, ...]: x with sh - 1 zeros between its rows (and columns), padded by dh (KH - 1) - ph
 * (oph more at the end; a negative padding crops), then conv2d with the weight's channels swapped and its taps reversed (conv2d's gradient)
 */
final class ConvTranspose2d extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, array|int $stride = 1, array|int $padding = 0,
        array|int $outputPadding = 0, array|int $dilation = 1)
    {
        $two = static fn($v) => is_array($v) ? $v : [$v, $v];
        [$sh, $sw] = $two($stride); [$ph, $pw] = $two($padding); [$oh, $ow] = $two($outputPadding); [$dh, $dw] = $two($dilation);
        [$n, $c, $h, $wd] = $x->shape->toArray();
        [$ci, $co, $kh, $kw] = $weight->shape->toArray();
        if ($ci !== $c) throw new \ValueError("ConvTranspose2d: the weight has $ci input channels, x $c (groups other than 1: not here)");
        if ($oh >= max($sh, $dh) || $ow >= max($sw, $dw)) throw new \ValueError('ConvTranspose2d: the output padding must be smaller than the stride or the dilation');
        if ($sh > 1 || $sw > 1) {   /* (sh - 1 zeros after each row, sw - 1 after each column; the last ones cut) */
            $x = new Reshape(new Pad(new Reshape($x, [$n, $c, $h, 1, $wd, 1]), [[0, 0], [0, 0], [0, 0], [0, $sh - 1], [0, 0], [0, $sw - 1]]), [$n, $c, $h * $sh, $wd * $sw]);
            $x = new Slice($x, [[null, null], [null, null], [0, ($h - 1) * $sh + 1], [0, ($wd - 1) * $sw + 1]]);
        }
        $lo = [$dh * ($kh - 1) - $ph, $dw * ($kw - 1) - $pw];
        $hi = [$lo[0] + $oh, $lo[1] + $ow];
        $x = new Pad($x, [[0, 0], [0, 0], [max(0, $lo[0]), max(0, $hi[0])], [max(0, $lo[1]), max(0, $hi[1])]]);
        if (min(...$lo, ...$hi) < 0) {   /* (more padding than the taps reach: the edges cropped) */
            $sz = $x->shape->toArray();
            $x = new Slice($x, [[null, null], [null, null], [max(0, -$lo[0]), $sz[2] - max(0, -$hi[0])], [max(0, -$lo[1]), $sz[3] - max(0, -$hi[1])]]);
        }
        $w = new Permute(new Flip($weight, [2, 3]), [1, 0, 2, 3]);
        parent::__construct(new Conv2d($x, $w, $bias, 1, 0, [$dh, $dw]));
    }
}
