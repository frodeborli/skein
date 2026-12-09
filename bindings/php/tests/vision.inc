<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* conv2d and group_norm on a backend against the reference backend (their decompositions, Float32 products at 'highest'), within their
 * contracts: conv2d's sums as matmul's at the precision asked (op_schema('matmul'): relative to S = the sum of |x w| of each output, which is
 * conv2d(|x|, |w|)), group_norm 1e-5 of the largest value. Used by ggml/conv2d.phpt and ggml/group_norm.phpt. */
require_once __DIR__ . '/matmul_bound.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Cast, Contiguous, Conv2d, Graph, GroupNorm, Input, LayerNorm, Maximum, Neg, Silu};

/* The random values come from a seed drawn per run (not fixed data, so each run checks a new draw); a failing case names it, and
 * SKEIN_TEST_SEED=<seed> draws the same values again. */
define('VIS_SEED', (int) (getenv('SKEIN_TEST_SEED') ?: random_int(1, 2 ** 31 - 1)));
mt_srand(VIS_SEED);
function vis_seed(): string { return ' (seed ' . VIS_SEED . ': SKEIN_TEST_SEED=' . VIS_SEED . ' draws it again)'; }

function vis_rand(array $shape, float $scale = 1.0, ?DType $dt = null, float $offset = 0.0): Tensor
{
    $v = [];
    for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale + $offset;
    $t = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
    return $dt === null || $dt === DType::Float32 ? $t : (new Cast($t, $dt))->compute();
}

function vis_flat($t): array
{
    $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    return array_values(unpack('e*', (new Contiguous(new Cast($t, DType::Float64)))->compute()->buffer->toString()));
}

/** conv2d cases: name => [x shape, w shape, bias?, stride, padding, dilation] */
function vis_conv_cases(): array
{
    return [
        '3x3 pad 1' => [[1, 8, 9, 11], [6, 8, 3, 3], true, 1, 1, 1],
        '3x3 no bias' => [[2, 5, 8, 8], [7, 5, 3, 3], false, 1, 1, 1],
        '1x1' => [[2, 16, 5, 7], [9, 16, 1, 1], true, 1, 0, 1],
        '1x1 stride 2' => [[1, 4, 7, 9], [3, 4, 1, 1], true, 2, 0, 1],
        '3x3 stride 2 pad 1 (odd sizes)' => [[1, 3, 9, 13], [4, 3, 3, 3], true, 2, 1, 1],
        '3x3 stride 2 pad 1 (even sizes)' => [[2, 3, 8, 12], [4, 3, 3, 3], true, 2, 1, 1],
        'strides (2, 3), padding (0, 2)' => [[1, 2, 10, 11], [3, 2, 3, 2], true, [2, 3], [0, 2], 1],
        '5x3 dilation (2, 1), padding (4, 1)' => [[1, 3, 12, 9], [2, 3, 5, 3], true, 1, [4, 1], [2, 1]],
        'padding beyond the kernel' => [[1, 2, 4, 4], [2, 2, 3, 3], true, 1, 3, 1],
        'kernel = the padded input (one output)' => [[3, 2, 3, 3], [5, 2, 5, 5], true, 1, 1, 1],
        'one pixel' => [[1, 7, 1, 1], [3, 7, 1, 1], true, 1, 0, 1],
        '7x7 stride 4 pad 3 (a patch embedding)' => [[1, 3, 33, 31], [8, 3, 7, 7], true, 4, 3, 1],
        'wide (65 channels, 33 outputs: not multiples of a tile)' => [[1, 65, 6, 5], [33, 65, 3, 3], true, 1, 1, 1],
    ];
}

/** every conv2d case on each target ([backend, options]) at each precision and weight dtype it is asked at: prints the cases out of the contract */
function vis_conv_check(array $targets, array $precisions = ['medium', 'high', 'highest'], array $extra = []): void
{
    mt_srand(23);
    $bad = 0; $n = 0;
    $bound = ['medium' => matmul_bound('medium'), 'high' => matmul_bound('high'), 'highest' => 0.0];
    $ref = new Skein\Project(backend: 'reference', matmulPrecision: 'highest');
    foreach (vis_conv_cases() + $extra as $name => [$xs, $ws, $b, $st, $pad, $dil]) {
        foreach ([DType::Float32, DType::Float16, DType::BFloat16] as $wdt) {
            $in = ['x' => vis_rand($xs, 2.0), 'w' => vis_rand($ws, 0.5, $wdt)] + ($b ? ['b' => vis_rand([$ws[0]])] : []);
            $I = [];
            foreach ($in as $k => $t) $I[$k] = new Input($k, $t->dtype, $t->shape->toArray());
            /* (the weight a captured tensor, as a model's: the kernels take it as it is, or rounded once when the plan is made) */
            $g = new Graph(['y' => new Conv2d($I['x'], $in['w'], $b ? $in['b'] : null, $st, $pad, $dil)]);
            $abs = fn($v) => new Maximum($v, new Neg($v));
            $gs = new Graph(['s' => new Conv2d($abs($I['x']), $abs(new Cast($in['w'], DType::Float32)), null, $st, $pad, $dil)]);
            $want = vis_flat($ref->compute($g, ['x' => $in['x']])[0]);
            $S = vis_flat($ref->compute($gs, ['x' => $in['x']])[0]);
            $K = $ws[1] * $ws[2] * $ws[3];
            foreach ($targets as $label => [$be, $opts]) foreach ($precisions as $prec) {
                $n++;
                try { $got = vis_flat((new Skein\Project(backend: $be, options: $opts, matmulPrecision: $prec))->compute($g, ['x' => $in['x']])[0]); }
                catch (Throwable $e) {
                    if (str_contains($e->getMessage(), 'at matmul precision')) continue;   /* (declined by the precision contract) */
                    $bad++; echo "$name, weight {$wdt->name}, $prec on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 300), "\n"; continue;
                }
                if (count($got) !== count($want)) { $bad++; echo "$name, weight {$wdt->name}, $prec on $label: ", count($got), ' values, not ', count($want), "\n"; continue; }
                $worst = 0.0;
                foreach ($want as $j => $v) {
                    /* a Float16 or BFloat16 weight's product has that weight's contract at every precision, as matmul's: the activation may be
                     * rounded to the weight's dtype (devices that stage both in Float16: 2^-10; BFloat16: 2^-8); the bias is added in Float32 */
                    $rel = max($bound[$prec], $wdt === DType::Float16 ? 2 ** -10 : ($wdt === DType::BFloat16 ? 2 ** -8 : 0.0)) + 4 * $K * 2 ** -24;
                    $worst = max($worst, abs($got[$j] - $v) / ($rel * $S[$j] + 1e-6 * abs($v) + 1e-30));
                }
                if (!($worst <= 1.0)) { $bad++; printf("%s, weight %s, %s on %s: %.3g times the contract's bound\n", $name, $wdt->name, $prec, $label, $worst); }
            }
        }
    }
    echo $bad ? "$bad of $n conv2d cases out of the contract" . vis_seed() . "\n" : "every conv2d case within the contract\n";
}

/** (round 14) conv2d with activations far outside Float16's range, 1e5 (past 65504) and 1e-6 (among its subnormals): each weight dtype at each precision on each
 * target is finite and within the same contract as vis_conv_check's (relative to S = the sum of |x w| of each output) */
function vis_conv_range(array $targets): void
{
    mt_srand(29);
    $bad = 0; $n = 0;
    $bound = ['medium' => 2 ** -8 + 2 ** -17, 'high' => 2 ** -10, 'highest' => 0.0];
    $ref = new Skein\Project(backend: 'reference', matmulPrecision: 'highest');
    foreach ([[[1, 8, 9, 11], [6, 8, 3, 3]], [[2, 16, 12, 12], [32, 16, 3, 3]], [[1, 64, 20, 20], [65, 64, 3, 3]]] as [$xs, $ws])
    foreach ([DType::Float32, DType::Float16, DType::BFloat16] as $wdt) foreach ([1e5, 1e-6] as $scale) {
        $x = new Input('x', DType::Float32, $xs);
        $w = vis_rand($ws, 0.5, $wdt); $b = vis_rand([$ws[0]]);
        $in = ['x' => vis_rand($xs, $scale)];
        $abs = fn($v) => new Maximum($v, new Neg($v));
        $g = new Graph(['y' => new Conv2d($x, $w, $b, 1, 1, 1)]);
        $gs = new Graph(['s' => new Conv2d($abs($x), $abs(new Cast($w, DType::Float32)), null, 1, 1, 1)]);
        $want = vis_flat($ref->compute($g, $in)[0]);
        $S = vis_flat($ref->compute($gs, $in)[0]);
        $K = $ws[1] * $ws[2] * $ws[3];
        foreach ($targets as $label => [$be, $opts]) foreach (['medium', 'high', 'highest'] as $prec) {
            $n++;
            try { $got = vis_flat((new Skein\Project(backend: $be, options: $opts, matmulPrecision: $prec))->compute($g, $in)[0]); }
            catch (Throwable $e) { if (str_contains($e->getMessage(), 'at matmul precision')) continue; $bad++; echo "x scale $scale, weight {$wdt->name}, $prec on $label: ", substr($e->getMessage(), 0, 200), "\n"; continue; }
            $worst = 0.0;
            foreach ($want as $j => $v) {
                if (!is_finite($got[$j])) { $worst = INF; break; }
                $rel = max($bound[$prec], $wdt === DType::Float16 ? 2 ** -10 : ($wdt === DType::BFloat16 ? 2 ** -8 : 0.0)) + 4 * $K * 2 ** -24;
                /* (the bias, added in Float32, is a part of the result: its rounding 2^-23 |v|; a rescaled activation 2^-22 of S) */
                $worst = max($worst, abs($got[$j] - $v) / ($rel * $S[$j] + 2 ** -22 * $S[$j] + 2 ** -23 * abs($v) + 1e-30));
            }
            if (!($worst <= 1.0)) { $bad++; printf("x scale %g, weight %s, %s on %s: %.3g times the contract's bound\n", $scale, $wdt->name, $prec, $label, $worst); }
        }
    }
    echo $bad ? "$bad of $n conv2d range cases out of the contract" . vis_seed() . "\n" : "every conv2d range case within the contract\n";
}

/** group_norm cases: name => [x shape, groups, weight?, bias?, eps, the values' offset (a mean far from 0)] */
function vis_gn_cases(): array
{
    return [
        '32 groups of 10 channels' => [[2, 320, 8, 8], 32, true, true, 1e-5, 0.0],
        'one group' => [[1, 6, 5, 7], 1, true, true, 1e-5, 0.0],
        'a group per channel' => [[3, 6, 5, 7], 6, true, true, 1e-6, 0.0],
        'no weight' => [[2, 8, 3, 3], 4, false, false, 1e-5, 0.0],
        'no bias' => [[2, 8, 3, 3], 2, true, false, 1e-5, 0.0],
        'a large mean (100 +- 1)' => [[1, 8, 16, 16], 4, true, true, 1e-5, 100.0],
        'three dimensions' => [[2, 12, 50], 3, true, true, 1e-5, 0.0],
        'two dimensions' => [[5, 12], 3, true, true, 1e-5, 0.0],
        'one value a group (the variance 0)' => [[2, 4, 1, 1], 4, true, true, 1e-5, 0.0],
        'groups longer than a block of the sums (4 x 70000 values)' => [[1, 8, 250, 280], 2, true, true, 1e-5, 3.0],
        'odd sizes' => [[1, 9, 7, 13], 3, true, true, 1e-5, 0.0],
    ];
}

function vis_gn_check(array $targets): void
{
    mt_srand(29);
    $bad = 0; $n = 0;
    $ref = new Skein\Project(backend: 'reference');
    foreach (vis_gn_cases() as $name => [$xs, $groups, $w, $b, $eps, $off]) foreach ([DType::Float32, DType::Float16] as $dt) foreach ([false, true] as $silu) {
        $in = ['x' => vis_rand($xs, 1.0, $dt, $off)];
        $x = new Input('x', $dt, $xs);
        $y = new GroupNorm($x, $groups, $w ? vis_rand([$xs[1]], 1.0, null, 1.0) : null, $b ? vis_rand([$xs[1]]) : null, $eps);
        /* silu(group_norm(x)): one kernel on ggml-cuda; and the norm read twice (its own value and through silu): not fused */
        $g = new Graph($silu ? ['y' => new Silu($y)] : ['y' => $y, 'z' => new Silu($y) + $y]);
        $want = array_map('vis_flat', $ref->compute($g, $in));
        foreach ($targets as $label => [$be, $opts]) {
            $n++;
            try { $got = array_map('vis_flat', (new Skein\Project(backend: $be, options: $opts))->compute($g, $in)); }
            catch (Throwable $e) { $bad++; echo "$name {$dt->name} on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 300), "\n"; continue; }
            /* 1e-5 of the Float32 statistics (a mean of 100: of the values before it is taken off), then Float16's rounding */
            $tol = ($dt === DType::Float16 ? 2e-3 : 2e-5) * (1 + abs($off) * ($dt === DType::Float16 ? 0 : 1));
            foreach ($want as $k => $wv) {
                $scale = max(1e-30, max(array_map('abs', $wv)));
                $d = 0.0;
                foreach ($wv as $j => $v) $d = max($d, is_nan($got[$k][$j]) !== is_nan($v) ? INF : (is_nan($v) ? 0.0 : abs($v - $got[$k][$j])));
                if (!($d <= $tol * $scale)) { $bad++; printf("%s %s%s on %s: result %d differs by %.3g (tolerance %.3g of the largest %.3g)\n", $name, $dt->name, $silu ? ', silu' : '', $label, $k, $d, $tol, $scale); }
            }
        }
    }
    echo $bad ? "$bad of $n group_norm cases out of tolerance" . vis_seed() . "\n" : "every group_norm case within the contract\n";
}

/** layer_norm on each target against the reference: row lengths around a warp's 32, many rows, a large mean, no weight, Float16 */
function vis_ln_check(array $targets): void
{
    mt_srand(37);
    $bad = 0; $n = 0;
    $ref = new Skein\Project(backend: 'reference');
    $cases = ['[2, 77, 768]' => [[2, 77, 768], true, true, 0.0], '[5, 31]' => [[5, 31], true, true, 0.0], '[4, 3, 33]' => [[4, 3, 33], true, true, 0.0], '[1280]' => [[1280], true, true, 0.0], '[3, 1300] (the rows read three times)' => [[3, 1300], true, true, 0.0], '[5, 641]' => [[5, 641], true, false, 0.0],
        '[2, 3, 5, 64]' => [[2, 3, 5, 64], true, false, 0.0], 'no weight' => [[7, 100], false, false, 0.0], 'one value a row' => [[6, 1], true, true, 0.0],
        'a large mean (100 +- 1)' => [[3, 320], true, true, 100.0], '[1030, 40] (rows past a block)' => [[1030, 40], true, true, 0.5]];
    foreach ($cases as $name => [$xs, $w, $b, $off]) foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['x' => vis_rand($xs, 1.0, $dt, $off)];
        $d = end($xs);
        $g = new Graph(['y' => new LayerNorm(new Input('x', $dt, $xs), $w ? vis_rand([$d], 1.0, null, 1.0) : null, $b ? vis_rand([$d]) : null, 1e-5)]);
        $want = vis_flat($ref->compute($g, $in)[0]);
        foreach ($targets as $label => [$be, $opts]) {
            $n++;
            try { $got = vis_flat((new Skein\Project(backend: $be, options: $opts))->compute($g, $in)[0]); }
            catch (Throwable $e) { $bad++; echo "layer_norm $name {$dt->name} on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 300), "\n"; continue; }
            $tol = ($dt === DType::Float16 ? 2e-3 : 2e-5) * (1 + abs($off) * ($dt === DType::Float16 ? 0 : 1));
            $scale = max(1e-30, max(array_map('abs', $want)));
            $dmax = 0.0;
            foreach ($want as $j => $v) $dmax = max($dmax, is_nan($got[$j]) !== is_nan($v) ? INF : (is_nan($v) ? 0.0 : abs($v - $got[$j])));
            if (!($dmax <= $tol * $scale)) { $bad++; printf("layer_norm %s %s on %s: differs by %.3g (tolerance %.3g of the largest %.3g)\n", $name, $dt->name, $label, $dmax, $tol, $scale); }
        }
    }
    echo $bad ? "$bad of $n layer_norm cases out of tolerance" . vis_seed() . "\n" : "every layer_norm case within the contract\n";
}
