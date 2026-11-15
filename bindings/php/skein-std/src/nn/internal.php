<?php
/** Helpers of Skein\nn's functions, not part of its API: they may change without notice */

namespace Skein\nn\internal;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\{pad, slice};

function pool2d(Tensor|Expression $x, array|int $kernel, array|int|null $stride, array|int $padding, bool $max): Expression
{
    [$kh, $kw] = is_array($kernel) ? $kernel : [$kernel, $kernel];
    [$sh, $sw] = $stride === null ? [$kh, $kw] : (is_array($stride) ? $stride : [$stride, $stride]);
    [$ph, $pw] = is_array($padding) ? $padding : [$padding, $padding];
    [, , $h, $wd] = $x->shape->toArray();
    if ($ph || $pw) $x = pad($x, [[0, 0], [0, 0], [$ph, $ph], [$pw, $pw]], $max ? -INF : 0);
    $ho = intdiv($h + 2 * $ph - $kh, $sh) + 1;
    $wo = intdiv($wd + 2 * $pw - $kw, $sw) + 1;
    $y = null;
    for ($i = 0; $i < $kh; $i++) for ($j = 0; $j < $kw; $j++) {
        $s = slice($x, [[null, null], [null, null], [$i, $i + $sh * ($ho - 1) + 1, $sh], [$j, $j + $sw * ($wo - 1) + 1, $sw]]);
        $y = $y === null ? $s : ($max ? \Skein\maximum($y, $s) : $y + $s);
    }
    return $max ? $y + 0 : $y / ($kh * $kw);
}

/** the reduction of per-element losses */
function reduce_loss(Tensor|Expression $l, string $reduction): Tensor|Expression
{
    return match ($reduction) {
        'mean' => \Skein\mean($l),
        'sum' => \Skein\sum($l),
        'none' => $l,
        default => throw new \ValueError("reduction must be 'mean', 'sum' or 'none', not '$reduction'"),
    };
}

/** the Parameters of $of (Skein\nn\parameters()) without an Rng's (Skein\train\Rng: its seed and counter) */
function model_parameters(Expression|\Skein\Graph|array $of): array
{
    return array_filter(\Skein\nn\parameters($of), fn(\Skein\Parameter $p) => $p->name !== 'rng.seed' && $p->name !== 'rng.offset');
}
