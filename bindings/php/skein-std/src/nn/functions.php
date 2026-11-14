<?php
/**
 * Layers as plain functions over Skein's operations (PyTorch's layouts: a weight [out, in], images [N, C, H, W]); the parameters are whatever the
 * caller gives (Inputs of a training graph, Parameters, tensors). Initialisation schemes (PyTorch's formulas, Philox numbers: Skein\train\Rng).
 * docs/feature-ledger.md, round 25, says why each is a composition.
 */

namespace Skein\nn;

use Buffers\{DType, Tensor};
use Skein\Expression;
use Skein\train\Rng;
use function Skein\{matmul, permute_dims, take, reshape, slice, pad, concat, cast, attention, layer_norm, gelu, silu, less};

/** x W^T (+ b): torch.nn.functional.linear */
function linear(Tensor|Expression $x, Tensor|Expression $w, Tensor|Expression|null $b = null): Expression
{
    $y = matmul($x, permute_dims($w, [1, 0]));
    return $b === null ? $y : $y + $b;
}

/** the rows of $table at $ids: torch.nn.functional.embedding */
function embedding(Tensor|Expression $ids, Tensor|Expression $table): Expression
{
    return take($table, $ids, 0);
}

/**
 * Dropout (training): each element kept with probability 1 - p, scaled by 1 / (1 - p); the mask from $rng (Philox: the same mask on every backend for
 * the same seed and offset). Not training, or p = 0: x.
 */
function dropout(Tensor|Expression $x, float $p, Rng $rng, bool $training = true): Tensor|Expression
{
    if (!$training || $p == 0.0) return $x;
    if ($p >= 1.0) return $x * 0.0;
    $keep = cast(less($p, $rng->uniform($x->shape->toArray())), $x->dtype);
    return $x * $keep * (1.0 / (1.0 - $p));
}

/**
 * conv1d (torch.nn.functional.conv1d, groups 1): x [N, C, L], w [O, C, K] (+ b [O]); stride, padding (zeros), dilation. Composed: the K shifted
 * views of x (strided slices) stacked into [N, C K, L'] and one product with w [O, C K].
 */
function conv1d(Tensor|Expression $x, Tensor|Expression $w, Tensor|Expression|null $b = null, int $stride = 1, int $padding = 0, int $dilation = 1): Expression
{
    [$n, $c, $l] = $x->shape->toArray();
    [$o, $cw, $k] = $w->shape->toArray();
    if ($cw !== $c) throw new \ValueError("conv1d(): the weight has $cw input channels, x $c (groups other than 1: not here)");
    if ($padding) $x = pad($x, [[0, 0], [0, 0], [$padding, $padding]]);
    $lp = $l + 2 * $padding;
    $lo = intdiv($lp - $dilation * ($k - 1) - 1, $stride) + 1;
    $cols = [];
    for ($i = 0; $i < $k; $i++) $cols[] = reshape(slice($x, [[null, null], [null, null], [$i * $dilation, $i * $dilation + $stride * ($lo - 1) + 1, $stride]]), [$n, $c, 1, $lo]);
    $col = reshape(concat($cols, 2), [$n, $c * $k, $lo]);
    $y = matmul(reshape($w, [$o, $c * $k]), $col);   /* [N, O, L'] */
    return $b === null ? $y : $y + reshape($b, [1, $o, 1]);
}

/** conv2d (torch.nn.functional.conv2d, groups 1): x [N, C, H, W], w [O, C, KH, KW] (+ b [O]); the same composition over KH KW shifted views */
function conv2d(Tensor|Expression $x, Tensor|Expression $w, Tensor|Expression|null $b = null, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1): Expression
{
    [$sh, $sw] = is_array($stride) ? $stride : [$stride, $stride];
    [$ph, $pw] = is_array($padding) ? $padding : [$padding, $padding];
    [$dh, $dw] = is_array($dilation) ? $dilation : [$dilation, $dilation];
    [$n, $c, $h, $wd] = $x->shape->toArray();
    [$o, $cw, $kh, $kw] = $w->shape->toArray();
    if ($cw !== $c) throw new \ValueError("conv2d(): the weight has $cw input channels, x $c (groups other than 1: not here)");
    if ($ph || $pw) $x = pad($x, [[0, 0], [0, 0], [$ph, $ph], [$pw, $pw]]);
    $ho = intdiv($h + 2 * $ph - $dh * ($kh - 1) - 1, $sh) + 1;
    $wo = intdiv($wd + 2 * $pw - $dw * ($kw - 1) - 1, $sw) + 1;
    $cols = [];
    for ($i = 0; $i < $kh; $i++) for ($j = 0; $j < $kw; $j++)
        $cols[] = reshape(slice($x, [[null, null], [null, null], [$i * $dh, $i * $dh + $sh * ($ho - 1) + 1, $sh], [$j * $dw, $j * $dw + $sw * ($wo - 1) + 1, $sw]]), [$n, $c, 1, $ho * $wo]);
    $col = reshape(concat($cols, 2), [$n, $c * $kh * $kw, $ho * $wo]);
    $y = reshape(matmul(reshape($w, [$o, $c * $kh * $kw]), $col), [$n, $o, $ho, $wo]);
    return $b === null ? $y : $y + reshape($b, [1, $o, 1, 1]);
}

/**
 * max and average pooling of x [N, C, H, W] over windows of $kernel (stride: the kernel's by default), with $padding on both sides (-inf for the
 * maximum; zeros for the average, which divides by the whole window: torch's count_include_pad). The windows are strided slices of x, folded
 * with maximum (the gradient goes to the maximum of each window) or summed
 */
function max_pool2d(Tensor|Expression $x, array|int $kernel, array|int|null $stride = null, array|int $padding = 0): Expression
{
    return pool2d($x, $kernel, $stride, $padding, true);
}

function avg_pool2d(Tensor|Expression $x, array|int $kernel, array|int|null $stride = null, array|int $padding = 0): Expression
{
    return pool2d($x, $kernel, $stride, $padding, false);
}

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

/** a two-layer MLP: linear, activation ('gelu', 'gelu_tanh', 'relu', 'silu'), linear; $p: fc1.weight, fc1.bias, fc2.weight, fc2.bias (biases optional) */
function mlp(Tensor|Expression $x, array $p, string $activation = 'gelu'): Expression
{
    $h = linear($x, $p['fc1.weight'], $p['fc1.bias'] ?? null);
    $h = match ($activation) {
        'gelu' => gelu($h), 'gelu_tanh' => gelu($h, true), 'silu' => silu($h), 'relu' => \Skein\maximum($h, 0.0),
        default => throw new \ValueError("mlp(): no activation '$activation'"),
    };
    return linear($h, $p['fc2.weight'], $p['fc2.bias'] ?? null);
}

/**
 * A pre-norm transformer block (GPT-2's): x + proj(attention(ln1(x))), then + mlp(ln2(...)); x [B, T, D], $heads heads, causal. $p: ln1.weight, ln1.bias,
 * attn.weight [3D, D], attn.bias, proj.weight, proj.bias, ln2.weight, ln2.bias, fc1.*, fc2.* (mlp()). Dropout ($rng, $p_drop) after the attention
 * and the MLP when training.
 */
function transformer_block(Tensor|Expression $x, array $p, int $heads, bool $causal = true, ?Rng $rng = null, float $pDrop = 0.0, string $activation = 'gelu_tanh'): Expression
{
    [$b, $t, $d] = $x->shape->toArray();
    $hd = intdiv($d, $heads);
    $qkv = linear(layer_norm($x, $p['ln1.weight'], $p['ln1.bias'] ?? null), $p['attn.weight'], $p['attn.bias'] ?? null);
    $part = fn(int $k) => permute_dims(reshape(slice($qkv, [[null, null], [null, null], [$k * $d, ($k + 1) * $d]]), [$b, $t, $heads, $hd]), [0, 2, 1, 3]);
    $a = reshape(permute_dims(attention($part(0), $part(1), $part(2), null, null, $causal), [0, 2, 1, 3]), [$b, $t, $d]);
    $a = linear($a, $p['proj.weight'], $p['proj.bias'] ?? null);
    if ($rng) $a = dropout($a, $pDrop, $rng);
    $x = $x + $a;
    $m = mlp(layer_norm($x, $p['ln2.weight'], $p['ln2.bias'] ?? null), $p, $activation);
    if ($rng) $m = dropout($m, $pDrop, $rng);
    return $x + $m;
}

/* ---- losses (torch.nn.functional's, reduction 'mean', 'sum' or 'none'): compositions, so every backend runs them and grad() differentiates them ---- */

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

/** (x - y)^2: F.mse_loss */
function mse_loss(Tensor|Expression $x, Tensor|Expression $y, string $reduction = 'mean'): Tensor|Expression
{
    $d = $x - $y;
    return reduce_loss($d * $d, $reduction);
}

/** |x - y|: F.l1_loss */
function l1_loss(Tensor|Expression $x, Tensor|Expression $y, string $reduction = 'mean'): Tensor|Expression
{
    return reduce_loss(\Skein\abs($x - $y), $reduction);
}

/** 0.5 d^2 where |d| < delta, delta (|d| - 0.5 delta) beyond: F.huber_loss (smooth_l1_loss is huber_loss / delta) */
function huber_loss(Tensor|Expression $x, Tensor|Expression $y, string $reduction = 'mean', float $delta = 1.0): Tensor|Expression
{
    $d = \Skein\abs($x - $y);
    $q = \Skein\minimum($d, $delta);   /* (the quadratic part; the rest is linear: 0.5 q^2 + delta (d - q)) */
    return reduce_loss($q * $q * 0.5 + ($d - $q) * $delta, $reduction);
}

/** -(y log sigmoid(x) + (1 - y) log(1 - sigmoid(x))), as max(x, 0) - x y + log(1 + exp(-|x|)) (stable for large |x|): F.binary_cross_entropy_with_logits */
function binary_cross_entropy_with_logits(Tensor|Expression $x, Tensor|Expression $y, string $reduction = 'mean'): Tensor|Expression
{
    return reduce_loss(\Skein\maximum($x, 0.0) - $x * $y + \Skein\log1p(\Skein\exp(-\Skein\abs($x))), $reduction);
}

/** -logp[i, target_i] of log-probabilities [N, C] and Int64 targets [N]: F.nll_loss (no weights, no ignore_index) */
function nll_loss(Tensor|Expression $logp, Tensor|Expression $target, string $reduction = 'mean'): Tensor|Expression
{
    $picked = \Skein\take_along_axis($logp, \Skein\reshape($target, [$target->shape->toArray()[0], 1]), 1);
    return reduce_loss(-\Skein\reshape($picked, [$target->shape->toArray()[0]]), $reduction);
}

/** sum q (log q - log p) of log-probabilities $logp (the input) and probabilities $q (the target): F.kl_div(logp, q); 'batchmean' divides the
 * sum by the first dimension (what torch recommends); q = 0 contributes 0 */
function kl_div(Tensor|Expression $logp, Tensor|Expression $q, string $reduction = 'batchmean'): Tensor|Expression
{
    $l = \Skein\where(\Skein\less(0.0, $q), $q * (\Skein\log(\Skein\maximum($q, 1e-38)) - $logp), 0.0);
    return $reduction === 'batchmean' ? \Skein\sum($l) / (float)$logp->shape->toArray()[0] : reduce_loss($l, $reduction);
}
