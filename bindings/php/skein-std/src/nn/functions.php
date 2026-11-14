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
function linear(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null): Expression
{
    $y = matmul($x, permute_dims($weight, [1, 0]));
    return $bias === null ? $y : $y + $bias;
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
function conv1d(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, int $stride = 1, int $padding = 0, int $dilation = 1): Expression
{
    [$n, $c, $l] = $x->shape->toArray();
    [$o, $cw, $k] = $weight->shape->toArray();
    if ($cw !== $c) throw new \ValueError("conv1d(): the weight has $cw input channels, x $c (groups other than 1: not here)");
    if ($padding) $x = pad($x, [[0, 0], [0, 0], [$padding, $padding]]);
    $lp = $l + 2 * $padding;
    $lo = intdiv($lp - $dilation * ($k - 1) - 1, $stride) + 1;
    $cols = [];
    for ($i = 0; $i < $k; $i++) $cols[] = reshape(slice($x, [[null, null], [null, null], [$i * $dilation, $i * $dilation + $stride * ($lo - 1) + 1, $stride]]), [$n, $c, 1, $lo]);
    $col = reshape(concat($cols, 2), [$n, $c * $k, $lo]);
    $y = matmul(reshape($weight, [$o, $c * $k]), $col);   /* [N, O, L'] */
    return $bias === null ? $y : $y + reshape($bias, [1, $o, 1]);
}

/** conv2d (torch.nn.functional.conv2d, groups 1): x [N, C, H, W], w [O, C, KH, KW] (+ b [O]); the same composition over KH KW shifted views */
function conv2d(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null, array|int $stride = 1, array|int $padding = 0, array|int $dilation = 1): Expression
{
    [$sh, $sw] = is_array($stride) ? $stride : [$stride, $stride];
    [$ph, $pw] = is_array($padding) ? $padding : [$padding, $padding];
    [$dh, $dw] = is_array($dilation) ? $dilation : [$dilation, $dilation];
    [$n, $c, $h, $wd] = $x->shape->toArray();
    [$o, $cw, $kh, $kw] = $weight->shape->toArray();
    if ($cw !== $c) throw new \ValueError("conv2d(): the weight has $cw input channels, x $c (groups other than 1: not here)");
    if ($ph || $pw) $x = pad($x, [[0, 0], [0, 0], [$ph, $ph], [$pw, $pw]]);
    $ho = intdiv($h + 2 * $ph - $dh * ($kh - 1) - 1, $sh) + 1;
    $wo = intdiv($wd + 2 * $pw - $dw * ($kw - 1) - 1, $sw) + 1;
    $cols = [];
    for ($i = 0; $i < $kh; $i++) for ($j = 0; $j < $kw; $j++)
        $cols[] = reshape(slice($x, [[null, null], [null, null], [$i * $dh, $i * $dh + $sh * ($ho - 1) + 1, $sh], [$j * $dw, $j * $dw + $sw * ($wo - 1) + 1, $sw]]), [$n, $c, 1, $ho * $wo]);
    $col = reshape(concat($cols, 2), [$n, $c * $kh * $kw, $ho * $wo]);
    $y = reshape(matmul(reshape($weight, [$o, $c * $kh * $kw]), $col), [$n, $o, $ho, $wo]);
    return $bias === null ? $y : $y + reshape($bias, [1, $o, 1, 1]);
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

/**
 * Batch normalisation of x [N, C, ...] per channel (torch.nn.functional.batch_norm). Training: x normalised with the batch's mean and variance
 * (over every axis but C; the variance divided by the count), and the running statistics moved toward the batch's: (1 - momentum) running +
 * momentum batch (the variance divided by the count less one, as torch keeps it). Not training: x normalised with the running statistics.
 * Then times $weight, plus $bias ([C] each, optional). Returns [y, running mean, running variance] (not training: those given).
 */
function batch_norm(Tensor|Expression $x, Tensor|Expression $mean, Tensor|Expression $var, Tensor|Expression|null $weight, Tensor|Expression|null $bias,
    bool $training, float $momentum = 0.1, float $eps = 1e-5): array
{
    $shape = $x->shape->toArray();
    $c = $shape[1];
    $at = array_fill(0, count($shape), 1);
    $at[1] = $c;   /* (a per-channel value against x: [1, C, 1, ...]) */
    $axes = array_values(array_diff(range(0, count($shape) - 1), [1]));
    if ($training) {
        $m = \Skein\mean($x, $axes);
        $v = \Skein\variance($x, $axes);
        $n = intdiv((int)array_product($shape), $c);
        [$useM, $useV] = [$m, $v];
        $mean = $mean * (1.0 - $momentum) + $m * $momentum;
        $var = $var * (1.0 - $momentum) + $v * ($momentum * $n / max(1, $n - 1));
    } else [$useM, $useV] = [$mean, $var];
    $y = ($x - reshape($useM, $at)) * reshape(\Skein\rsqrt($useV + $eps), $at);
    if ($weight !== null) $y = $y * reshape($weight, $at);
    if ($bias !== null) $y = $y + reshape($bias, $at);
    return [$y, $mean, $var];
}

/**
 * Group normalisation of x [N, C, ...] (torch.nn.functional.group_norm): the C channels in $groups groups, each sample's group normalised with its
 * own mean and variance (no running statistics: the same in training and not), then times $weight, plus $bias ([C] each, optional)
 */
function group_norm(Tensor|Expression $x, int $groups, Tensor|Expression|null $weight = null, Tensor|Expression|null $bias = null, float $eps = 1e-5): Expression
{
    $shape = $x->shape->toArray();
    [$n, $c] = $shape;
    if ($c % $groups) throw new \ValueError("group_norm(): $c channels do not divide into $groups groups");
    $g = reshape($x, [$n, $groups, intdiv((int)array_product($shape), $n * $groups)]);
    $y = reshape(($g - \Skein\mean($g, 2, true)) * \Skein\rsqrt(\Skein\variance($g, 2, true) + $eps), $shape);
    $at = array_fill(0, count($shape), 1);
    $at[1] = $c;
    if ($weight !== null) $y = $y * reshape($weight, $at);
    if ($bias !== null) $y = $y + reshape($bias, $at);
    return $y;
}

/** x [N, C, H, W] made $scale times larger in H and W, each value repeated (torch's interpolate, mode 'nearest', an integer scale) */
function upsample_nearest2d(Tensor|Expression $x, int $scale): Expression
{
    [$n, $c, $h, $w] = $x->shape->toArray();
    $r = \Skein\broadcast_to(reshape($x, [$n, $c, $h, 1, $w, 1]), [$n, $c, $h, $scale, $w, $scale]);
    return reshape($r, [$n, $c, $h * $scale, $w * $scale]);
}

/**
 * One step of an LSTM (torch.nn.LSTM's cell): x [B, I], the state [h, c] ([B, H] each); $p: weight_ih [4H, I], weight_hh [4H, H], bias_ih and bias_hh
 * [4H] (optional), the gates in torch's order (input, forget, cell, output). Returns [h, c]
 */
function lstm_cell(Tensor|Expression $x, Tensor|Expression $h, Tensor|Expression $c, array $p): array
{
    $z = linear($x, $p['weight_ih'], $p['bias_ih'] ?? null) + linear($h, $p['weight_hh'], $p['bias_hh'] ?? null);
    $hs = $h->shape->toArray()[1];
    $gate = fn(int $k) => slice($z, [[null, null], [$k * $hs, ($k + 1) * $hs]]);
    $c = \Skein\sigmoid($gate(1)) * $c + \Skein\sigmoid($gate(0)) * \Skein\tanh($gate(2));
    return [\Skein\sigmoid($gate(3)) * \Skein\tanh($c), $c];
}

/**
 * One step of a GRU (torch.nn.GRU's cell): x [B, I], h [B, H]; $p: weight_ih [3H, I], weight_hh [3H, H], bias_ih and bias_hh [3H] (optional), the gates
 * in torch's order (reset, update, new; the reset gate scales the hidden part of the new gate, its bias included). Returns h
 */
function gru_cell(Tensor|Expression $x, Tensor|Expression $h, array $p): Expression
{
    $a = linear($x, $p['weight_ih'], $p['bias_ih'] ?? null);
    $b = linear($h, $p['weight_hh'], $p['bias_hh'] ?? null);
    $hs = $h->shape->toArray()[1];
    $part = fn(Expression $z, int $k) => slice($z, [[null, null], [$k * $hs, ($k + 1) * $hs]]);
    $r = \Skein\sigmoid($part($a, 0) + $part($b, 0));
    $u = \Skein\sigmoid($part($a, 1) + $part($b, 1));
    $n = \Skein\tanh($part($a, 2) + $r * $part($b, 2));
    return (1.0 - $u) * $n + $u * $h;
}

/**
 * An LSTM over a sequence x [T, B, I] (torch.nn.LSTM, one layer, sequence first), from the state [h0, c0] ([B, H] each; zeros when null): a scan
 * of lstm_cell() over T, so the step is compiled once. Returns [outputs [T, B, H], h, c] (the last state)
 */
function lstm(Tensor|Expression $x, array $p, Tensor|Expression|null $h0 = null, Tensor|Expression|null $c0 = null): array
{
    [$t, $b] = $x->shape->toArray();
    $hs = $p['weight_hh']->shape->toArray()[1];
    $zero = fn() => \Skein\broadcast_to(cast(0.0, $x->dtype), [$b, $hs]);
    [$last, $ys] = \Skein\scan(function (array $s, callable $row) use ($x, $p) {
        [$h, $c] = lstm_cell($row($x), $s['h'], $s['c'], $p);
        return [['h' => $h, 'c' => $c], ['y' => $h]];
    }, ['h' => $h0 ?? $zero(), 'c' => $c0 ?? $zero()], $t);
    return [$ys['y'], $last['h'], $last['c']];
}

/** a GRU over a sequence x [T, B, I] (torch.nn.GRU, one layer, sequence first) from h0 ([B, H]; zeros when null): a scan of gru_cell(). Returns [outputs [T, B, H], h] */
function gru(Tensor|Expression $x, array $p, Tensor|Expression|null $h0 = null): array
{
    [$t, $b] = $x->shape->toArray();
    $hs = $p['weight_hh']->shape->toArray()[1];
    [$last, $ys] = \Skein\scan(function (array $s, callable $row) use ($x, $p) {
        $h = gru_cell($row($x), $s['h'], $p);
        return [['h' => $h], ['y' => $h]];
    }, ['h' => $h0 ?? \Skein\broadcast_to(cast(0.0, $x->dtype), [$b, $hs])], $t);
    return [$ys['y'], $last['h']];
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
 * attn.weight [3D, D], attn.bias, proj.weight, proj.bias, ln2.weight, ln2.bias, fc1.*, fc2.* (mlp()). Dropout ($rng, $dropout) after the attention
 * and the MLP when training. $masked: which keys each position may NOT look at (Bool [T, T] or [B, 1, T, T], true: masked, PyTorch's boolean attn_mask; an encoder's padding), as attention()'s.
 */
function transformer_block(Tensor|Expression $x, array $p, int $heads, bool $causal = true, ?Rng $rng = null, float $dropout = 0.0, string $activation = 'gelu_tanh',
    Tensor|Expression|null $masked = null): Expression
{
    [$b, $t, $d] = $x->shape->toArray();
    $hd = intdiv($d, $heads);
    $qkv = linear(layer_norm($x, $p['ln1.weight'], $p['ln1.bias'] ?? null), $p['attn.weight'], $p['attn.bias'] ?? null);
    $part = fn(int $k) => permute_dims(reshape(slice($qkv, [[null, null], [null, null], [$k * $d, ($k + 1) * $d]]), [$b, $t, $heads, $hd]), [0, 2, 1, 3]);
    $a = reshape(permute_dims(attention($part(0), $part(1), $part(2), $masked, null, $causal), [0, 2, 1, 3]), [$b, $t, $d]);
    $a = linear($a, $p['proj.weight'], $p['proj.bias'] ?? null);
    if ($rng) $a = dropout($a, $dropout, $rng);
    $x = $x + $a;
    $m = mlp(layer_norm($x, $p['ln2.weight'], $p['ln2.bias'] ?? null), $p, $activation);
    if ($rng) $m = dropout($m, $dropout, $rng);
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
function nll_loss(Tensor|Expression $logp, Tensor|Expression $targets, string $reduction = 'mean'): Tensor|Expression
{
    $picked = \Skein\take_along_axis($logp, \Skein\reshape($targets, [$targets->shape->toArray()[0], 1]), 1);
    return reduce_loss(-\Skein\reshape($picked, [$targets->shape->toArray()[0]]), $reduction);
}

/** sum q (log q - log p) of log-probabilities $logp (the input) and probabilities $q (the target): F.kl_div(logp, q); 'batchmean' divides the
 * sum by the first dimension (what torch recommends); q = 0 contributes 0 */
function kl_div(Tensor|Expression $logp, Tensor|Expression $q, string $reduction = 'batchmean'): Tensor|Expression
{
    $l = \Skein\where(\Skein\less(0.0, $q), $q * (\Skein\log(\Skein\maximum($q, 1e-38)) - $logp), 0.0);
    return $reduction === 'batchmean' ? \Skein\sum($l) / (float)$logp->shape->toArray()[0] : reduce_loss($l, $reduction);
}
