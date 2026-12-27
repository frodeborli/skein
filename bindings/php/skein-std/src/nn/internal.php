<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/** Helpers of Skein\nn's classes and functions, not part of its API: they may change without notice */

namespace Skein\nn\internal;

use Buffers\{DType, Tensor};
use Skein\{Expression, Input, Maximum, Mean, Pad, Slice, Sum};

/** max or average pooling (functional\MaxPool2d, functional\AvgPool2d): the windows as strided slices of x, folded with Maximum or summed */
function pool2d(Tensor|Expression $x, array|int $kernel, array|int|null $stride, array|int $padding, bool $max): Expression
{
    [$kh, $kw] = is_array($kernel) ? $kernel : [$kernel, $kernel];
    [$sh, $sw] = $stride === null ? [$kh, $kw] : (is_array($stride) ? $stride : [$stride, $stride]);
    [$ph, $pw] = is_array($padding) ? $padding : [$padding, $padding];
    [, , $h, $wd] = $x->shape->toArray();
    if ($ph || $pw) $x = new Pad($x, [[0, 0], [0, 0], [$ph, $ph], [$pw, $pw]], $max ? -INF : 0);
    $ho = intdiv($h + 2 * $ph - $kh, $sh) + 1;
    $wo = intdiv($wd + 2 * $pw - $kw, $sw) + 1;
    /* (widen round 14) one window over the whole of an unpadded input (global average pooling, ResNet's last): one sum over both axes. As kh kw
     * one-element slices it was 49 slices and adds for ResNet-50's 7 x 7, each slice's gradient a padding of the whole */
    if (!$max && $ho === 1 && $wo === 1 && !$ph && !$pw && $kh === $h && $kw === $wd) return new Sum($x, [2, 3], true) / ($kh * $kw);
    $y = null;
    for ($i = 0; $i < $kh; $i++) for ($j = 0; $j < $kw; $j++) {
        $s = new Slice($x, [[null, null], [null, null], [$i, $i + $sh * ($ho - 1) + 1, $sh], [$j, $j + $sw * ($wo - 1) + 1, $sw]]);
        $y = $y === null ? $s : ($max ? new Maximum($y, $s) : $y + $s);
    }
    return $max ? $y + 0 : $y / ($kh * $kw);
}

/** the reduction of per-element losses */
function reduce_loss(Tensor|Expression $l, string $reduction): Tensor|Expression
{
    return match ($reduction) {
        'mean' => new Mean($l),
        'sum' => new Sum($l),
        'none' => $l,
        default => throw new \ValueError("reduction must be 'mean', 'sum' or 'none', not '$reduction'"),
    };
}

/** the Parameters of $of (Skein\nn\parameters()) without an Rng's (Skein\train\Rng: its seed and counter) */
function model_parameters(Expression|\Skein\Graph|array $of): array
{
    return array_filter(\Skein\nn\parameters($of), fn(string $k) => $k !== 'rng.seed' && $k !== 'rng.offset', ARRAY_FILTER_USE_KEY);
}

/**
 * Training or not, for the layers that differ (Dropout, BatchNorm2d, TransformerBlock's dropout): one Input named 'training' (Bool, 0-d) that they
 * all share, so a model has one such hole. It is false unless given (its default): a Trainer's steps fill it with true, and compute(['training' =>
 * true]) does too.
 */
function training(): Input
{
    static $t = new Input('training', DType::Bool, [], default: false);
    return $t;
}

/** an unnamed hole of $x's dtype and shape (a symbolic dimension: unknown), for a layer's stage whose composition needs the sizes */
function hole_like(Expression|Tensor $x): Input
{
    return new Input(null, $x->dtype, array_map(fn($d) => is_int($d) ? $d : null, $x->shape->toArray()));
}

/**
 * $new, loaded from a file or a checkpoint (in host memory), where $old, the value it replaces, is: on a device (a Trainer on one GPU keeps its Parameters,
 * its weights and its optimizer's state there) the load goes there too, as the one device's values stay: in host memory they went up and down with every step
 */
function placed_like(\Buffers\Tensor $new, \Buffers\Tensor $old): \Buffers\Tensor
{
    $at = $old->buffer->device;
    return $at->hostAccessible ? $new : $new->to($at);
}
