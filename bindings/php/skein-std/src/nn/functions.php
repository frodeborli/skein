<?php
/**
 * Layers as plain functions over Skein's operations (PyTorch's layouts: a weight [out, in], images [N, C, H, W]); the parameters are whatever the
 * caller gives (Inputs of a training graph, Parameters, tensors). Initialisation schemes (PyTorch's formulas, Philox numbers: Skein\train\Rng).
 * docs/feature-ledger.md, round 25, says why each is a composition.
 */

namespace Skein\nn;

use Buffers\{DType, Tensor};
use Skein\{Expression, Graph, Parameter};
use Skein\train\Rng;
use function Skein\nn\internal\{pool2d, reduce_loss};
use function Skein\{matmul, permute_dims, take, reshape, slice, pad, concat, cast, attention, layer_norm, gelu, silu, less};

/** x W^T (+ b), an affine map: torch.nn.functional.linear (the layer is Linear, its starting values init\linear_weights()) */
function affine(Tensor|Expression $x, Tensor|Expression $weight, Tensor|Expression|null $bias = null): Expression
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
 * the same seed and offset). Not training, or p = 0: x. $training: a bool, or a Bool Expression (the layers' shared Input 'training'), both computed then and
 * one chosen.
 */
function dropout(Tensor|Expression $x, float $p, Rng $rng, bool|Expression $training = true): Tensor|Expression
{
    if ($training === false || $p == 0.0) return $x;
    $y = $p >= 1.0 ? $x * 0.0 : $x * cast(less($p, $rng->uniform($x->shape->toArray())), $x->dtype) * (1.0 / (1.0 - $p));
    return $training === true ? $y : \Skein\where($training, $y, $x);
}

/**
 * The Parameters of what $of computes (an Expression, a Graph, or a list of Expressions), by name, as PyTorch's state_dict names them: by the
 * property path that holds them, found by walking the public properties (and arrays of them) of the classes that extend Expression ($this->conv1
 * holds a Conv2d: conv1.weight; $this->blocks[0]->fc: blocks.0.fc.weight), in the order they are declared; a Parameter made with a name keeps
 * it (name: overrides the path). Then the Parameters only the recipe reads (its operands, a scan's body): their own names, else "parameter.<n>".
 * Two Parameters of one name are an error that names them. $trainable: only those (true) or only the others (false); null: all.
 *
 * @return array<string, Parameter>
 */
function parameters(Expression|Graph|array $of, ?bool $trainable = null): array
{
    $outs = $of instanceof Graph ? array_values(array_filter($of->outputs, fn($e) => $e instanceof Expression)) : ($of instanceof Expression ? [$of] : array_values($of));
    static $props = [];   // per class: its public properties declared in userland (a layer's, a model's)
    $named = new \SplObjectStorage();   // Parameter => its name
    $seen = new \SplObjectStorage();
    $walk = function (mixed $v, string $path) use (&$walk, &$props, $named, $seen) {
        if (is_array($v)) { foreach ($v as $k => $x) $walk($x, $path === '' ? (string)$k : "$path.$k"); return; }
        if ($v instanceof Parameter) { if (!$named->offsetExists($v)) $named[$v] = $v->name ?? $path; return; }
        if (!$v instanceof Expression || $seen->offsetExists($v)) return;
        $seen[$v] = true;
        $props[$v::class] ??= (new \ReflectionClass($v))->isUserDefined() ? array_map(fn(\ReflectionProperty $p) => $p->getName(), array_filter((new \ReflectionClass($v))
            ->getProperties(\ReflectionProperty::IS_PUBLIC), fn(\ReflectionProperty $p) => $p->getDeclaringClass()->isUserDefined() && !$p->isStatic())) : [];
        foreach ($props[$v::class] as $k) if (isset($v->$k)) $walk($v->$k, $path === '' ? $k : "$path.$k");
    };
    foreach ($outs as $o) $walk($o, '');
    /* the rest: what the recipe reads (operands; a Parameter's update; a scan's body through the Graph) */
    $stack = array_reverse($outs);
    $visited = new \SplObjectStorage();
    $rest = [];
    while ($stack) {
        $e = array_pop($stack);
        if ($visited->offsetExists($e)) continue;
        $visited[$e] = true;
        if ($e instanceof Parameter) { if (!$named->offsetExists($e)) $rest[] = $e; if ($e->update !== null) $stack[] = $e->update; continue; }
        foreach (array_reverse($e->operands) as $o) if ($o instanceof Expression) $stack[] = $o;
    }
    foreach (($of instanceof Graph ? $of : new Graph($outs))->parameters as $p) if (!$named->offsetExists($p) && !in_array($p, $rest, true)) $rest[] = $p;
    $k = 0;
    foreach ($rest as $p) $named[$p] = $p->name ?? 'parameter.' . $k++;
    $r = [];
    foreach ($named as $p) {
        $n = $named[$p];
        if (isset($r[$n])) throw new \ValueError("parameters(): two Parameters are named '$n': name them apart (hold the layers in properties of their own, or give them names: new Linear(8, 16, name: 'fc1'))");
        $r[$n] = $p;
    }
    /* a model's Parameters that the recipe does not read (a layer held but not used): theirs too, as PyTorch lists every module's */
    return $trainable === null ? $r : array_filter($r, fn(Parameter $p) => $p->trainable === $trainable);
}

/**
 * @return array<string, Tensor> the numbers of the Parameters of $of by name (parameters()), without an Rng's seed and counter ("rng.seed",
 * "rng.offset": the random numbers' state, not the model's; Trainer::save() keeps them): PyTorch's state_dict()
 */
function state_dict(Expression|Graph|array $of): array
{
    return array_map(fn(Parameter $p) => $p->value, internal\model_parameters($of));
}

/** sets the Parameters of $of (as state_dict() names them) from $values or a safetensors file: load_into(); PyTorch's load_state_dict() */
function load_state_dict(Expression|Graph|array $of, array|string $values, bool $strict = true): void
{
    load_into(internal\model_parameters($of), $values, $strict);
}

/**
 * Sets the numbers of the Parameters $params (name => Parameter) from $values (name => Tensor) or a safetensors file (a PyTorch state_dict saved
 * with safetensors), each copied into memory of its own in the Parameter's dtype. $strict: every Parameter given a value, and no value without one.
 */
function load_into(array $params, array|string $values, bool $strict = true): void
{
    if (is_string($values)) {
        $w = new \Skein\safetensors\Weights($values);
        $values = [];
        foreach ($w->names() as $n) $values[$n] = $w->get($n);
    }
    if ($strict && ($missing = array_diff_key($params, $values))) throw new \ValueError('load(): no value for ' . implode(', ', array_keys($missing)));
    if ($strict && ($extra = array_diff_key($values, $params))) throw new \ValueError('load(): no place for ' . implode(', ', array_keys($extra)));
    foreach (array_intersect_key($values, $params) as $n => $t) {
        $p = $params[$n];
        $want = $p->value->shape->toArray();
        if ($t->shape->toArray() !== $want) throw new \ValueError("load(): '$n' is [" . implode(', ', $t->shape->toArray()) . '], the Parameter [' . implode(', ', $want) . ']');
        $p->assign(\Buffers\Buffer::fromString(cast(\Skein\contiguous($t), $p->value->dtype)->compute()->buffer->toString())->view($p->value->dtype, $want));
    }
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

/**
 * Batch normalisation of x [N, C, ...] per channel (torch.nn.functional.batch_norm). Training: x normalised with the batch's mean and variance
 * (over every axis but C; the variance divided by the count), and the running statistics moved toward the batch's: (1 - momentum) running +
 * momentum batch (the variance divided by the count less one, as torch keeps it). Not training: x normalised with the running statistics.
 * Then times $weight, plus $bias ([C] each, optional). Returns [y, running mean, running variance] (not training: those given). $training: a bool,
 * or a Bool Expression (the layers' shared Input 'training'), both computed then and one chosen.
 */
function batch_norm(Tensor|Expression $x, Tensor|Expression $mean, Tensor|Expression $var, Tensor|Expression|null $weight, Tensor|Expression|null $bias,
    bool|Expression $training, float $momentum = 0.1, float $eps = 1e-5): array
{
    if ($training instanceof Expression) {   /* (both, one chosen: the layers' Input 'training') */
        [$y, $m, $v] = batch_norm($x, $mean, $var, $weight, $bias, true, $momentum, $eps);
        [$y0] = batch_norm($x, $mean, $var, $weight, $bias, false, $momentum, $eps);
        return [\Skein\where($training, $y, $y0), \Skein\where($training, $m, $mean), \Skein\where($training, $v, $var)];
    }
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
    $g = reshape($x, [$n, $groups, intdiv((int)array_product(array_slice($shape, 1)), $groups)]);   /* ($n may be symbolic: a batch) */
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
    $z = affine($x, $p['weight_ih'], $p['bias_ih'] ?? null) + affine($h, $p['weight_hh'], $p['bias_hh'] ?? null);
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
    $a = affine($x, $p['weight_ih'], $p['bias_ih'] ?? null);
    $b = affine($h, $p['weight_hh'], $p['bias_hh'] ?? null);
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
    $h = affine($x, $p['fc1.weight'], $p['fc1.bias'] ?? null);
    $h = match ($activation) {
        'gelu' => gelu($h), 'gelu_tanh' => gelu($h, true), 'silu' => silu($h), 'relu' => \Skein\maximum($h, 0.0),
        default => throw new \ValueError("mlp(): no activation '$activation'"),
    };
    return affine($h, $p['fc2.weight'], $p['fc2.bias'] ?? null);
}

/**
 * A pre-norm transformer block (GPT-2's): x + proj(attention(ln1(x))), then + mlp(ln2(...)); x [B, T, D], $heads heads, causal. $p: ln1.weight, ln1.bias,
 * attn.weight [3D, D], attn.bias, proj.weight, proj.bias, ln2.weight, ln2.bias, fc1.*, fc2.* (mlp()). Dropout ($rng, $dropout) after the attention
 * and the MLP when training ($training: a bool, or a Bool Expression: the layers' Input 'training'). $masked: which keys each position may NOT look at (Bool [T, T] or [B, 1, T, T], true: masked, PyTorch's boolean attn_mask; an encoder's padding), as attention()'s.
 */
function transformer_block(Tensor|Expression $x, array $p, int $heads, bool $causal = true, ?Rng $rng = null, float $dropout = 0.0, string $activation = 'gelu_tanh',
    Tensor|Expression|null $masked = null, bool|Expression $training = true): Expression
{
    [$b, $t, $d] = $x->shape->toArray();
    $hd = intdiv($d, $heads);
    $qkv = affine(layer_norm($x, $p['ln1.weight'], $p['ln1.bias'] ?? null), $p['attn.weight'], $p['attn.bias'] ?? null);
    $part = fn(int $k) => permute_dims(reshape(slice($qkv, [[null, null], [null, null], [$k * $d, ($k + 1) * $d]]), [$b, $t, $heads, $hd]), [0, 2, 1, 3]);
    $a = reshape(permute_dims(attention($part(0), $part(1), $part(2), $masked, null, $causal), [0, 2, 1, 3]), [$b, $t, $d]);
    $a = affine($a, $p['proj.weight'], $p['proj.bias'] ?? null);
    if ($rng) $a = dropout($a, $dropout, $rng, $training);
    $x = $x + $a;
    $m = mlp(layer_norm($x, $p['ln2.weight'], $p['ln2.bias'] ?? null), $p, $activation);
    if ($rng) $m = dropout($m, $dropout, $rng, $training);
    return $x + $m;
}

/* ---- losses (torch.nn.functional's, reduction 'mean', 'sum' or 'none'): compositions, so every backend runs them and grad() differentiates them ---- */

/** (input - target)^2: F.mse_loss (every loss takes input, then target, as PyTorch's) */
function mse_loss(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean'): Tensor|Expression
{
    $d = $input - $target;
    return reduce_loss($d * $d, $reduction);
}

/** |input - target|: F.l1_loss */
function l1_loss(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean'): Tensor|Expression
{
    return reduce_loss(\Skein\abs($input - $target), $reduction);
}

/** 0.5 d^2 where |d| < delta, delta (|d| - 0.5 delta) beyond (d = input - target): F.huber_loss (smooth_l1_loss is huber_loss / delta) */
function huber_loss(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean', float $delta = 1.0): Tensor|Expression
{
    $d = \Skein\abs($input - $target);
    $q = \Skein\minimum($d, $delta);   /* (the quadratic part; the rest is linear: 0.5 q^2 + delta (d - q)) */
    return reduce_loss($q * $q * 0.5 + ($d - $q) * $delta, $reduction);
}

/** -(y log sigmoid(x) + (1 - y) log(1 - sigmoid(x))) of logits x = $input and labels y = $target, as max(x, 0) - x y + log(1 + exp(-|x|)) (stable for large |x|): F.binary_cross_entropy_with_logits */
function binary_cross_entropy_with_logits(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean'): Tensor|Expression
{
    return reduce_loss(\Skein\maximum($input, 0.0) - $input * $target + \Skein\log1p(\Skein\exp(-\Skein\abs($input))), $reduction);
}

/** -input[i, target_i] of log-probabilities $input [N, C] and Int64 class indices $target [N]: F.nll_loss (no weights, no ignore_index) */
function nll_loss(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'mean'): Tensor|Expression
{
    $picked = \Skein\take_along_axis($input, \Skein\reshape($target, [$target->shape->toArray()[0], 1]), 1);
    return reduce_loss(-\Skein\reshape($picked, [$target->shape->toArray()[0]]), $reduction);
}

/** sum q (log q - log p) of log-probabilities log p = $input and probabilities q = $target: F.kl_div(input, target); 'batchmean' divides the
 * sum by the first dimension (what torch recommends); q = 0 contributes 0 */
function kl_div(Tensor|Expression $input, Tensor|Expression $target, string $reduction = 'batchmean'): Tensor|Expression
{
    $l = \Skein\where(\Skein\less(0.0, $target), $target * (\Skein\log(\Skein\maximum($target, 1e-38)) - $input), 0.0);
    return $reduction === 'batchmean' ? \Skein\sum($l) / (float)$input->shape->toArray()[0] : reduce_loss($l, $reduction);
}
