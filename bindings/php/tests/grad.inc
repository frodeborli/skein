<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* grad(): the gradients against central finite differences, in Float64 on whatever backend computes. Each case: inputs (Tensors), a function of them
 * as Skein\Inputs returning one Expression or a list (non-float results are left out), and a tolerance; the loss is the sum of each float result
 * times a fixed random tensor. Every float input is differentiated; up to 12 of its elements are perturbed by h. */
use Buffers\{Buffer, DType, Tensor};
use Skein\Input;

use Skein\{Adamw, Arange, Attention, AttentionKv, BatchNorm, Cast, CausalConv1d, Concat, Contiguous, Conv2d, CrossEntropy, Erf, Exp, GatedDeltaRule, SsmScan, Gelu, LayerNorm, Less, Log, MatMul, Max, Maximum, Mul, Neg, Pad, Pow, Reduction, Reshape, RmsNorm, Rope, Sigmoid, Silu, Sin, Slice, Softmax, Sum, Take, UpdateSlice, Where};

function gfd_rand(array $shape, float $scale = 1.0, float $off = 0.0): Tensor
{
    $v = [];
    for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = $off + (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale;
    return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, $shape);
}

function gfd_ints(array $shape, array $v, DType $dt = DType::Int64): Tensor
{
    return (new Cast(Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape), $dt))->compute();
}

function gfd_flat($t): array
{
    return array_values(unpack('e*', (new Contiguous(new Cast($t, DType::Float64)))->compute()->buffer->toString()));
}

function gfd_isfloat(?DType $d): bool
{
    return in_array($d, [DType::Float64, DType::Float32, DType::Float16, DType::BFloat16], true);
}

/** compute() with the inputs it takes of $vals (a gradient may not depend on all of them; extra bindings are errors) */
function gfd_compute(Skein\Expression $e, array $vals): Tensor
{
    for (;;) {
        try {
            return $e->compute($vals);
        } catch (ValueError $x) {
            if (!preg_match("/^Unknown input '(.*)'$/", $x->getMessage(), $m)) throw $x;
            unset($vals[$m[1]]);
        }
    }
}

/** "name: ok" or the worst element; $h the step, $tol relative to the largest gradient magnitude of the input (at least 1) */
function gfd_check(string $name, array $vals, callable $f, float $tol = 1e-6, float $h = 1e-5): string
{
    $ins = [];
    foreach ($vals as $k => $t) $ins[$k] = new Input($k, $t->dtype, $t->shape->toArray());
    $outs = $f($ins);
    if (!is_array($outs)) $outs = [$outs];
    $loss = null;
    foreach ($outs as $o) {
        if (!gfd_isfloat($o->dtype)) continue;
        $r = gfd_rand(gfd_compute($o, $vals)->shape->toArray());
        $term = new Sum(new Mul(new Cast($o, DType::Float64), $r));
        $loss = $loss === null ? $term : $loss + $term;
    }
    $wrt = [];
    foreach ($ins as $k => $in) if (gfd_isfloat($in->dtype)) $wrt[$k] = $in;
    $gs = Skein\grad($loss, $wrt);
    $worst = 0.0; $at = '';
    foreach ($wrt as $k => $in) {
        if ($gs[$k]->dtype !== $vals[$k]->dtype) return "$name: the gradient of $k is {$gs[$k]->dtype->name}";
        $g = gfd_flat(gfd_compute($gs[$k], $vals));
        $x = gfd_flat($vals[$k]);
        $n = count($x);
        $scale = \max(1.0, \max(array_map('abs', $g)));
        $pick = $n <= 12 ? range(0, $n - 1) : array_map(fn($j) => (int)($j * ($n - 1) / 11), range(0, 11));
        foreach ($pick as $e) {
            $v = $vals;
            $y = [];
            foreach ([1, -1] as $s) {
                $xp = $x; $xp[$e] += $s * $h;
                $v[$k] = (new Cast(Buffer::fromString(pack('e*', ...$xp))->view(DType::Float64, $vals[$k]->shape->toArray()), $vals[$k]->dtype))->compute();
                $y[] = gfd_flat(gfd_compute($loss, $v))[0];
            }
            $d = abs(($y[0] - $y[1]) / (2 * $h) - $g[$e]) / $scale;
            if ($d > $worst) { $worst = $d; $at = sprintf("%s[%d]: grad %.9g, finite difference %.9g", $k, $e, $g[$e], ($y[0] - $y[1]) / (2 * $h)); }
        }
    }
    return $worst <= $tol ? "$name: ok" : sprintf("%s: %.3g > %.3g at %s", $name, $worst, $tol, $at);
}

/** cases for comparing a backend's gradients with the reference backend's (Float32): name => [inputs, fn(Inputs)] */
function gfd_backend_cases(): array
{
    mt_srand(9);
    $x = fn($s, $sc = 1.0, $o = 0.0) => (new Cast(gfd_rand($s, $sc, $o), DType::Float32))->compute();
    $sn = fn(array $shape, float $scale, int $seed) => (function () use ($shape, $scale, $seed) { $v = []; for ($q = 0, $n = array_product($shape); $q < $n; $q++) $v[] = $scale * sin(1.7 * $q + 2.3 * $seed); return Buffers\Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); })();
    $pos = gfd_ints([1], [4]);
    $cases = [
        'slices, pads, concat' => [['a' => $x([5, 6])], fn($i) => [new Slice($i['a'], [[1, 4], [null, null, 2]]), new Pad($i['a'], [[1, 0], [0, 2]], 0.5), new Concat([$i['a'], new Exp($i['a'])], 1)]],
        'update_slice' => [['a' => $x([4, 5]), 'v' => $x([2, 3])], fn($i) => new UpdateSlice($i['a'], new Mul($i['v'], $i['v']), [1, 2])],
        'pow, erf, maximum, where' => [['a' => $x([3, 4], 1, 2), 'b' => $x([3, 4])], fn($i) => [new Pow($i['a'], $i['b']), new Erf($i['b']), new Maximum($i['a'], $i['b'] + 2.0), new Where(new Less($i['b'], 0.0), new Sin($i['a']), $i['b'])]],
        'max, sum' => [['a' => $x([3, 5])], fn($i) => [new Max($i['a'], 1), new Sum($i['a'], 0)]],
        'matmul, take' => [['a' => $x([3, 4]), 'b' => $x([4, 5])], fn($i) => [new MatMul($i['a'], $i['b']), new Take($i['b'], gfd_ints([3], [0, 3, 3]), 0), new Take($i['b'], gfd_ints([2], [4, 1]), 1)]],
        'cross-entropy (as skein-std writes it)' => [['a' => $x([5, 11], 3)], function ($i) {
            $s = $i['a'] - new Max($i['a'], 1, true);
            return new Neg(new Take(new Reshape($s - new Log(new Sum(new Exp($s), 1, true)), [-1]), gfd_ints([5], [0, 21, 25, 36, 51])));
        }],
        'norms, activations' => [['a' => $x([3, 8]), 'w' => $x([8])], fn($i) => [new RmsNorm($i['a'], $i['w']), new LayerNorm($i['a'], $i['w'], $i['w']), new Softmax($i['a']), new Silu($i['a']), new Gelu($i['a'])]],
        'rope' => [['a' => $x([1, 2, 3, 64])], fn($i) => new Rope($i['a'], gfd_ints([3], [0, 5, 40]), 10000.0)],
        'cross_entropy (the named operation)' => [['a' => $x([5, 11], 3)], fn($i) => new CrossEntropy($i['a'], gfd_ints([5], [0, 10, 3, 3, 7]))],
        'cross_entropy [B, T, V], ignore_index, none' => [['a' => $x([2, 3, 11], 3)], fn($i) => [new CrossEntropy($i['a'], gfd_ints([2, 3], [0, -100, 10, 3, 3, -100]), Reduction::Mean, -100),
            new CrossEntropy($i['a'], gfd_ints([2, 3], [0, 1, 10, 3, 3, 2]), Reduction::None)]],
        'adamw' => [['p' => $x([6]), 'g' => $x([6]), 'm' => $x([6], 0.1), 'v' => $x([6], 0.1, 0.2)], fn($i) => array_values((new Adamw($i['p'], $i['g'], $i['m'], $i['v'], (new Cast(gfd_ints([], [3]), DType::Float32))->compute(), 0.1, 0.9, 0.99, 1e-3, 0.05))->results)],
        'attention' => [['q' => $x([1, 4, 3, 16]), 'k' => $x([1, 2, 5, 16]), 'v' => $x([1, 2, 5, 16])], fn($i) => new Attention($i['q'], $i['k'], $i['v'], new Less(new Reshape(new Arange(0, 3), [3, 1]) + 2, new Reshape(new Arange(0, 5), [1, 5])))],
        'attention_kv (a dynamic position)' => [['q' => $x([1, 3, 64]), 'k' => $x([1, 3, 32]), 'v' => $x([1, 3, 32]), 'kc' => $x([1, 2, 9, 16]), 'vc' => $x([1, 2, 9, 16]), 'p' => $pos],
            fn($i) => array_values((new AttentionKv($i['q'], $i['k'], $i['v'], $i['kc'], $i['vc'], $i['p'], 4, 2))->results)],
        'causal_conv1d' => [['a' => $x([1, 3, 6]), 's' => $x([1, 6, 3]), 'w' => $x([6, 4])], fn($i) => array_values((new CausalConv1d($i['a'], $i['s'], $i['w'], true))->results)],
        'gated_delta_rule' => [['q' => $x([1, 3, 2, 8]), 'k' => $x([1, 3, 2, 8]), 'v' => $x([1, 3, 4, 8]), 'g' => $x([1, 3, 4], 0.5), 'b' => $x([1, 3, 4], 0.5), 's' => $x([1, 4, 8, 8], 0.3)],
            fn($i) => array_values((new GatedDeltaRule($i['q'], $i['k'], $i['v'], new Neg(new Exp($i['g'])), new Sigmoid($i['b']), $i['s']))->results)],
        /* (its inputs come from a sine, not from mt_rand: the draws of the cases before it, and the loss weights drawn after them, stay as they were) */
        'ssm_scan' => [['x' => $sn([1, 3, 4, 8], 1.0, 1), 'dt' => $sn([1, 3, 4], 0.5, 2), 'a' => $sn([4], 0.5, 3), 'b' => $sn([1, 3, 2, 6], 1.0, 4), 'c' => $sn([1, 3, 2, 6], 1.0, 5), 's' => $sn([1, 4, 8, 6], 0.3, 6)],
            fn($i) => array_values((new SsmScan($i['x'], $i['dt'], new Neg(new Exp($i['a'])), $i['b'], $i['c'], $i['s']))->results)],
        /* (widen round 11: conv2d_grad; a stride and padding, inputs from a sine as ssm_scan's) */
        'batch_norm' => [['x' => $sn([3, 4, 5, 2], 1.0, 10), 'w' => $sn([4], 0.5, 11), 'b' => $sn([4], 0.5, 12)], fn($i) => [new BatchNorm($i['x'], $i['w'], $i['b'])]],
        'conv2d' => [['x' => $sn([2, 3, 7, 6], 1.0, 7), 'w' => $sn([4, 3, 3, 3], 0.5, 8), 'b' => $sn([4], 0.5, 9)], fn($i) => [new Conv2d($i['x'], $i['w'], $i['b'], 2, 1)]],
    ];
    return $cases;
}

/** grad() of each case on the targets (label => [backend, options]) against the reference: the gradients and the loss within $tol($label) of the largest; prints what is not */
function gfd_backend_check(array $targets, callable $tol): int
{
    $bad = 0;
    foreach (gfd_backend_cases() as $name => [$vals, $f]) {
        $ins = [];
        foreach ($vals as $k => $t) $ins[$k] = new Skein\Input($k, $t->dtype, $t->shape->toArray());
        $loss = null;
        $terms = [];
        $outs = $f($ins);
        foreach (is_array($outs) ? $outs : [$outs] as $o) {
            if (!gfd_isfloat($o->dtype)) continue;
            $r = (new Cast(gfd_rand(gfd_compute($o, $vals)->shape->toArray()), DType::Float32))->compute();
            $term = $terms[] = new Sum(new Mul($o, $r));
            $loss = $loss === null ? $term : $loss + $term;
        }
        $wrt = array_filter($ins, fn($in) => gfd_isfloat($in->dtype));
        $g = new Skein\Graph(array_values(Skein\grad($loss, $wrt)) + ['loss' => $loss]);
        $want = array_map('gfd_flat', (new Skein\Project(backend: 'reference'))->compute($g, $vals));
        /* the loss is compared at the size of its terms: Float32 rounds the sum there, and terms that cancel leave a loss far smaller than its
         * rounding (slices, pads, concat: 2.06 - 4.05 + 1.93 = -0.064; ggml 1.0's ggml-cpu on the Mac, one ulp off in a term of 4, was 1.3e-5
         * of the loss) */
        $tg = new Skein\Graph($terms);
        $lscale = array_sum(array_map(fn($t) => abs(gfd_flat($t)[0]), (new Skein\Project(backend: 'reference'))->compute($tg, array_intersect_key($vals, $tg->inputs))));
        foreach ($targets as $label => [$be, $opts]) {
            try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Skein\Project(backend: $be, options: $opts))->compute($g, $vals)); }
            catch (Throwable $e) { if (str_contains($e->getMessage(), 'at matmul precision')) continue;   /* (a device that declines the product by its precision contract: ggml-metal's batched Float32 products) */
                $bad++; echo "$name on $label: ", $e->getMessage(), "\n"; continue; }
            foreach ($want as $j => $w) {
                $scale = \max(1e-30, \max(array_map('abs', $w)), $j === array_key_last($want) ? $lscale : 0.0);
                $diff = 0.0;
                foreach ($w as $e => $v) $diff = \max($diff, \abs($v - $got[$j][$e]));
                if (!($diff <= $tol($label) * $scale)) { $bad++; printf("%s on %s: output %s differs by %.3g of the largest\n", $name, $label, $j, $diff / $scale); }
            }
        }
    }
    return $bad;
}
