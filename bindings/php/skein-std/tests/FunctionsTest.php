<?php
use Buffers\{DType, Tensor};
use Skein\{Graph, Input};
use function Skein\{abs, mean, min, minimum, rsqrt, log1p, rms_norm, layer_norm, silu, gelu, softplus, l2_normalize, relu, leaky_relu, elu, softmax, log_softmax, argmax, repeat_interleave, tril_mask, cast};

t('mean, abs, min, minimum, rsqrt, log1p', function () {
    $x = F([1, -2, 3, 4, 5, -6], [2, 3]);
    close(flat(mean($x, 1)), [2 / 3, 1]);
    close(flat(mean($x, null)), [5 / 6]);
    close(flat(mean(F([2.5], []), null)), [2.5]);   // a 0-d tensor: was 'Index 0 is out of range' (range(0, -1) is [0, -1])
    close(flat(abs($x)), [1, 2, 3, 4, 5, 6]);
    close(flat(min($x, 1)), [-2, -6]);
    close(flat(minimum($x, 0.0)), [0, -2, 0, 0, 0, -6]);
    check(minimum($x, 0.0)->dtype === DType::Float32 && minimum(1, $x)->dtype === DType::Float32, 'minimum() with a PHP number keeps the dtype (was Float64)');
    close(flat(rsqrt(F([4.0, 16.0]))), [0.5, 0.25]);
    close(flat(log1p(F([0.0, 1.0]))), [0, log(2)]);
});

t('round 38 compositions (each checked against torch on every backend by tools/diffops): einsum, cumsum, sort, take_along_axis, round, logsumexp, max_pool2d', function () {
    $a = F([1, 2, 3, 4, 5, 6], [2, 3]);
    $b = F([1, 0, 2, 1, 0, 3], [3, 2]);
    close(flat(Skein\einsum('ij,jk->ik', $a, $b)), [5, 11, 14, 23]);
    close(flat(Skein\einsum('ij->j', $a)), [5, 7, 9]);
    close(flat(Skein\einsum('i,j', F([1, 2]), F([3, 4, 5]))), [3, 4, 5, 6, 8, 10]);
    close(flat(Skein\cumsum($a, 1)), [1, 3, 6, 4, 9, 15]);
    close(flat(Skein\cumprod(F([1, 2, 3, 4, 5]), 0)), [1, 2, 6, 24, 120]);
    [$v, $i] = Skein\sort(F([3, 1, 2, 1]), -1);
    close(flat($v), [1, 1, 2, 3]);
    close(flat($i), [1, 3, 2, 0]);   // (stable)
    close(flat(Skein\take_along_axis($a, Skein\cast(F([2, 0, -1, 1], [2, 2]), DType::Int64), 1)), [3, 1, 6, 5]);   // (the bug of the first version: strides multiplied twice)
    close(flat(Skein\round(F([0.5, 1.5, 2.5, -0.5, -1.5, 0.49]))), [0, 2, 2, 0, -2, 0]);
    close(flat(Skein\logsumexp(F([1000, 1000]))), [1000 + log(2)]);
    close(flat(Skein\nn\max_pool2d(F(range(1, 16), [1, 1, 4, 4]), 2)), [6, 8, 14, 16]);
});

t('round 39: linear algebra and Fourier transforms (each checked against torch on every backend by tools/diffops); einsum diagonals and "..."', function () {
    $a = F([4, 2, 0.6, 2, 5, 1, 0.6, 1, 3], [3, 3]);
    close(flat(Skein\linalg\cholesky($a)), [2, 0, 0, 1, 2, 0, 0.3, 0.35, 1.66958], 1e-4);
    close(flat(Skein\linalg\det($a)), [44.6], 1e-4);
    close(flat(Skein\linalg\eigvalsh($a)), [2.37247, 2.72251, 6.90502], 1e-4);
    close(flat(Skein\linalg\svdvals(F([1, 2, 3, 4, 5, 6], [3, 2]))), [9.52552, 0.51430], 1e-4);
    /* the gradient of det at a singular matrix: the cofactors (through LU it was wrong for a zero pivot before the last; torch gives zeros) */
    $s = new Skein\Input('s', DType::Float32, [3, 3]);
    [$g] = Skein\grad(Skein\linalg\det($s), [$s]);
    close(flat(P()->compute($g, ['s' => F([1, 0, 2, 3, 0, 1, 2, 0, 5], [3, 3])])), [0, -13, 0, 0, 1, 0, 0, 5, 0], 1e-4);
    [$re, $im] = Skein\fft\fft(F([1, 2, 3, 4]));
    close(flat($re), [10, -2, -2, -2]);
    close(flat($im), [0, 2, 0, -2]);
    close(flat(Skein\fft\irfft(...Skein\fft\rfft(F([1, 2, 3, 4, 5])), n: 5)), [1, 2, 3, 4, 5], 1e-5);
    close(flat(Skein\einsum('ii', F([1, 2, 3, 4], [2, 2]))), [5]);
    close(flat(Skein\einsum('...ij,...jk->...ik', F([1, 2, 3, 4], [1, 2, 2]), F([1, 0, 0, 1], [2, 2]))), [1, 2, 3, 4]);
});

t('rms_norm: Llama and Qwen3.5 conventions', function () {
    $x = F([1, 2, 3, 4], [1, 4]);
    $w = F([0.5, 1, 1.5, 2], [4]);
    $r = 1 / sqrt((1 + 4 + 9 + 16) / 4 + 1e-6);
    close(flat(rms_norm($x, $w, 1e-6)), array_map(fn($v, $ww) => $v * $r * $ww, [1, 2, 3, 4], [0.5, 1, 1.5, 2]));
    close(flat(rms_norm($x, $w, 1e-6, offset: true)), array_map(fn($v, $ww) => $v * $r * (1 + $ww), [1, 2, 3, 4], [0.5, 1, 1.5, 2]));
});

t('layer_norm', function () {
    $x = F([1, 2, 3, 6], [1, 4]);
    $mu = 3.0;
    $var = ((4 + 1 + 0 + 9) / 4);
    $s = 1 / sqrt($var + 1e-5);
    close(flat(layer_norm($x, F([1, 1, 1, 1]), F([0, 0, 0, 1]))), [(1 - $mu) * $s, (2 - $mu) * $s, 0, (6 - $mu) * $s + 1]);
});

t('silu, gelu, softplus, l2_normalize', function () {
    $v = [-3.0, -0.5, 0.0, 0.5, 3.0, 30.0];
    close(flat(silu(F($v))), array_map(fn($x) => $x / (1 + exp(-$x)), $v), 1e-5);
    $erf = function (float $x): float { // Abramowitz-Stegun is too coarse: series
        $s = 0.0; $t = $x; for ($n = 0; $n < 60; $n++) { $s += $t / (2 * $n + 1); $t *= -$x * $x / ($n + 1); } return 2 / sqrt(M_PI) * $s; };
    close(flat(gelu(F($v))), array_map(fn($x) => 0.5 * $x * (1 + $erf($x / sqrt(2))), array_slice($v, 0, 5)) + [5 => 30.0], 1e-4);
    close(flat(gelu(F([0.5, -1.0]), true)), [0.5 * 0.5 * (1 + tanh(0.7978845608 * (0.5 + 0.044715 * 0.125))), 0.5 * -1 * (1 + tanh(0.7978845608 * (-1 - 0.044715)))], 1e-5);
    close(flat(softplus(F($v))), array_map(fn($x) => $x > 20 ? $x : log(1 + exp($x)), $v), 1e-5);
    close(flat(l2_normalize(F([3, 4]), -1, 0.0)), [0.6, 0.8]);
});

t('relu, leaky_relu, elu (PyTorch\'s formulas)', function () {
    $v = [-3.0, -0.5, 0.0, 0.5, 3.0];
    close(flat(relu(F($v))), [0, 0, 0, 0.5, 3]);
    close(flat(leaky_relu(F($v))), [-0.03, -0.005, 0, 0.5, 3], 1e-6);
    close(flat(leaky_relu(F($v), 0.2)), [-0.6, -0.1, 0, 0.5, 3], 1e-6);
    close(flat(elu(F($v))), array_map(fn($x) => $x > 0 ? $x : exp($x) - 1, $v), 1e-6);
    close(flat(elu(F([-2.0, 30.0]), 0.5)), [0.5 * (exp(-2) - 1), 30], 1e-6);   // a large x: exp() of the positive side is never computed into the result
});

t('softmax, log_softmax, argmax', function () {
    $x = F([1, 2, 3, 1, 1, 1], [2, 3]);
    $e = [exp(1), exp(2), exp(3)];
    $s = array_sum($e);
    close(flat(softmax($x)), [$e[0] / $s, $e[1] / $s, $e[2] / $s, 1 / 3, 1 / 3, 1 / 3]);
    close(flat(log_softmax($x)), [log($e[0] / $s), log($e[1] / $s), log($e[2] / $s), log(1 / 3), log(1 / 3), log(1 / 3)], 1e-5);
    check(flat(argmax($x)) === [2, 0], 'argmax: ' . json_encode(flat(argmax($x))));
    check(flat(argmax(F([5, 5, 1]))) === [0]);
});

t('repeat_interleave, tril_mask', function () {
    $x = F([1, 2, 3, 4, 5, 6], [2, 3]);
    close(flat(repeat_interleave($x, 2, 0)), [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6]);
    close(flat(repeat_interleave($x, 2, 1)), [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]);
    check(array_map('intval', flat(tril_mask(3, 3))) === [1, 0, 0, 1, 1, 0, 1, 1, 1]);
});

t('norms in a graph with symbolic inputs agree with eager values', function () {
    $x = new Input('x', DType::Float32, [null, 4]);
    $g = new Graph(['y' => softmax(rms_norm($x, F([1, 1, 1, 1]), 1e-6))]);
    [$y] = P()->compute($g, ['x' => F([1, 2, 3, 4, 4, 3, 2, 1], [2, 4])]);
    $a = flat($y);
    close([array_sum(array_slice($a, 0, 4)), array_sum(array_slice($a, 4, 4))], [1, 1]);
});

t('rope: cos/sin tables, full and partial rotary, the interleaved (pairs) form', function () {
    $inv = Skein\rope_inv_freq(4, 10000.0);
    close(flat($inv), [1.0, 0.01]);
    [$c, $s] = Skein\rope_cos_sin(I([0, 3]), $inv);
    $a = [3 * 1.0, 3 * 0.01];
    close(flat($c), [1, 1, 1, 1, cos($a[0]), cos($a[1]), cos($a[0]), cos($a[1])]);
    $x = F([1, 2, 3, 4, 5, 6], [1, 6]);
    [$c, $s] = Skein\rope_cos_sin(I([3]), $inv);
    $full = flat(Skein\rope_tables(F([1, 2, 3, 4], [1, 4]), $c, $s));
    $cc = [cos($a[0]), cos($a[1]), cos($a[0]), cos($a[1])]; $ss = [sin($a[0]), sin($a[1]), sin($a[0]), sin($a[1])];
    close($full, [1 * $cc[0] + -3 * $ss[0], 2 * $cc[1] + -4 * $ss[1], 3 * $cc[2] + 1 * $ss[2], 4 * $cc[3] + 2 * $ss[3]], 1e-5);
    $part = flat(Skein\rope_tables($x, $c, $s, 4));
    close(array_slice($part, 4), [5, 6]);
    close(array_slice($part, 0, 4), $full, 1e-6);
    // interleaved: the pairs (x0, x1), (x2, x3) rotate by the angles of their frequency (the tables repeat each frequency twice in a row)
    $ci = F([cos($a[0]), cos($a[0]), cos($a[1]), cos($a[1])], [1, 4]); $si = F([sin($a[0]), sin($a[0]), sin($a[1]), sin($a[1])], [1, 4]);
    close(flat(Skein\rope_tables(F([1, 2, 3, 4], [1, 4]), $ci, $si, 0, true)), [1 * cos($a[0]) - 2 * sin($a[0]), 2 * cos($a[0]) + 1 * sin($a[0]), 3 * cos($a[1]) - 4 * sin($a[1]), 4 * cos($a[1]) + 3 * sin($a[1])], 1e-5);
});

t('attention: GQA agrees with a direct computation; causal mask; cache_set', function () {
    // 2 query heads share 1 kv head; Tq = 2, S = 3, D = 2
    $q = F([1, 0, 0, 1, 1, 1, -1, 1], [1, 2, 2, 2]);      // [B=1, Hq=2, Tq=2, D=2]
    $k = F([1, 0, 0, 1, 1, 1], [1, 1, 3, 2]);
    $v = F([1, 2, 3, 4, 5, 6], [1, 1, 3, 2]);
    $mask = Skein\logical_not(Skein\tril_mask(2, 3, 1));  // masked: query i may not look at the keys > i + 1
    $got = flat(Skein\attention($q, $k, $v, $mask));
    $qs = [[[1, 0], [0, 1]], [[1, 1], [-1, 1]]];
    $ks = [[1, 0], [0, 1], [1, 1]]; $vs = [[1, 2], [3, 4], [5, 6]];
    $want = [];
    foreach ($qs as $head) foreach ($head as $i => $qq) {
        $sc = []; foreach ($ks as $j => $kk) { $sc[$j] = $j <= $i + 1 ? ($qq[0] * $kk[0] + $qq[1] * $kk[1]) / sqrt(2) : -INF; }
        $mx = max($sc); $e = array_map(fn($x) => exp($x - $mx), $sc); $z = array_sum($e);
        $o = [0, 0]; foreach ($e as $j => $ee) { $o[0] += $ee / $z * $vs[$j][0]; $o[1] += $ee / $z * $vs[$j][1]; }
        array_push($want, ...$o);
    }
    close($got, $want, 1e-5);
    $c = F([0, 0, 0, 0, 0, 0], [1, 1, 3, 2]);
    close(flat(Skein\cache_set($c, F([7, 8], [1, 1, 1, 2]), I([1]))), [0, 0, 7, 8, 0, 0]);
});

t('gated delta rule: the chunked form equals the recurrent form token by token', function () {
    mt_srand(5);
    $B = 1; $T = 7; $H = 3; $dk = 4; $dv = 5;
    $rnd = fn($n) => array_map(fn() => mt_rand(-1000, 1000) / 1000.0, range(1, $n));
    $q = F($rnd($B * $T * $H * $dk), [$B, $T, $H, $dk]);
    $k = F($rnd($B * $T * $H * $dk), [$B, $T, $H, $dk]);
    $v = F($rnd($B * $T * $H * $dv), [$B, $T, $H, $dv]);
    $g = F(array_map(fn($x) => -\abs($x) * 0.5, $rnd($B * $T * $H)), [$B, $T, $H]);
    $beta = F(array_map(fn($x) => 1 / (1 + exp(-$x)), $rnd($B * $T * $H)), [$B, $T, $H]);
    $s0 = F($rnd($B * $H * $dk * $dv), [$B, $H, $dk, $dv]);
    [$o, $sT] = Skein\gated_delta_rule($q, $k, $v, $g, $beta, $s0);
    $S = $s0; $want = [];
    for ($i = 0; $i < $T; $i++) {
        $sl = fn($x, $nd) => Skein\slice($x, array_merge([[null, null]], [[$i, $i + 1]], array_fill(0, $nd - 2, [null, null])));
        [$oi, $S] = Skein\gated_delta_rule($sl($q, 4), $sl($k, 4), $sl($v, 4), $sl($g, 3), $sl($beta, 3), $S);
        $S = P()->compute($S);
        $want[] = flat($oi);
    }
    $got = flat($o);
    // the chunk's output is [B, T, H, dv]; each token's [B, 1, H, dv]
    $flatWant = []; foreach ($want as $w) foreach ($w as $x) $flatWant[] = $x;
    close($got, $flatWant, 1e-4, 'outputs');
    close(flat($sT), flat($S), 1e-4, 'final state');
});

t('cache_set_chunk writes T tokens at their positions, leaving the rest', function () {
    $c = F([1, 1, 2, 2, 3, 3, 4, 4], [1, 1, 4, 2]);
    $new = F([9, 9, 8, 8], [1, 1, 2, 2]);
    close(flat(Skein\cache_set_chunk($c, $new, I([1, 3]))), [1, 1, 9, 9, 3, 3, 8, 8]);
    close(flat(Skein\cache_set_chunk($c, F([7, 7], [1, 1, 1, 2]), I([0]))), [7, 7, 2, 2, 3, 3, 4, 4]);
});

foreach ([1, 3] as $T) {
    t("attention_kv ($T token" . ($T > 1 ? 's' : '') . "): the decomposition equals cache_set + attention", function () use ($T) {
        [$H, $Hk, $D, $MAX, $pos] = [4, 2, 8, 16, 5];
        mt_srand(11);
        $rnd = fn(array $shape) => F(array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, array_product($shape))), $shape);
        $in = ['q' => $rnd([1, $T, $H * $D]), 'k' => $rnd([1, $T, $Hk * $D]), 'v' => $rnd([1, $T, $Hk * $D]), 'kc' => $rnd([1, $Hk, $MAX, $D]), 'vc' => $rnd([1, $Hk, $MAX, $D]), 'pos' => I([$pos])];
        $x = fn(string $n, array $shape, DType $dt = DType::Float32) => new Input($n, $dt, $shape);
        [$o, $kc2, $vc2] = Skein\attention_kv($x('q', [1, $T, $H * $D]), $x('k', [1, $T, $Hk * $D]), $x('v', [1, $T, $Hk * $D]), $x('kc', [1, $Hk, $MAX, $D]), $x('vc', [1, $Hk, $MAX, $D]), $x('pos', [1], DType::Int64), $H, $Hk);
        $g = new Graph(['o' => $o, 'kc' => $kc2, 'vc' => $vc2]);
        // the previous formulation: where / one-hot cache writes, attention over the whole cache with a position mask
        $q4 = Skein\permute_dims(Skein\reshape($in['q'], [1, $T, $H, $D]), [0, 2, 1, 3]);
        $k4 = Skein\permute_dims(Skein\reshape($in['k'], [1, $T, $Hk, $D]), [0, 2, 1, 3]);
        $v4 = Skein\permute_dims(Skein\reshape($in['v'], [1, $T, $Hk, $D]), [0, 2, 1, 3]);
        $positions = Skein\iota(1, 0, $T) + $pos;
        $kc = $T === 1 ? Skein\cache_set($in['kc'], $k4, I([$pos])) : Skein\cache_set_chunk($in['kc'], $k4, $positions);
        $vc = $T === 1 ? Skein\cache_set($in['vc'], $v4, I([$pos])) : Skein\cache_set_chunk($in['vc'], $v4, $positions);
        $mask = Skein\less(Skein\reshape($positions, [$T, 1]), Skein\iota(2, 1, $MAX));   // masked: the keys after each token
        $want = flat(Skein\reshape(Skein\permute_dims(Skein\attention($q4, $kc, $vc, $mask), [0, 2, 1, 3]), [1, $T, $H * $D]));
        $ref = Skein\internal\reference()->compute($g, $in);
        close(flat($ref[0]), $want, 1e-5, 'output');
        close(flat($ref[1]), flat($kc), 1e-6, 'key cache');
    });
}

t('causal_conv1d: T tokens equal T single steps', function () {
    mt_srand(5);
    $rnd = fn(array $shape, float $sc = 1.0) => F(array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * 2 * $sc, range(1, array_product($shape))), $shape);
    [$B, $C, $K] = [1, 64, 4];
    $w = $rnd([$C, $K]);
    // T tokens at once equal the steps one after the other (the same products and sums)
    $x3 = $rnd([$B, 3, $C], 2); $s0 = $rnd([$B, $C, $K - 1], 2);
    [$y3, $n3] = Skein\causal_conv1d($x3, $s0, $w, true);
    $st = $s0; $ys = [];
    for ($t = 0; $t < 3; $t++) { [$yt, $st] = Skein\causal_conv1d(Skein\slice($x3, [[null, null], [$t, $t + 1]]), $st, $w, true); $ys = array_merge($ys, flat($yt)); $st = P()->compute($st); }
    close(flat($y3), $ys, 1e-6, 'T tokens y');
    close(flat($n3), flat($st), 0.0, 'T tokens state');
});

t('add_rms_norm: rms_norm(x + r) and x + r', function () {
    mt_srand(9);
    $vals = fn($n) => array_map(fn() => mt_rand(-2000, 2000) / 500, range(1, $n));
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['x' => P()->compute(cast(F($vals(3 * 96), [1, 3, 96]), $dt)), 'r' => P()->compute(cast(F($vals(3 * 96), [1, 3, 96]), $dt))];
        [$y, $sum] = Skein\add_rms_norm(new Input('x', $dt, [1, 3, 96]), new Input('r', $dt, [1, 3, 96]), F($vals(96), [96]), 1e-6, true);
        $g = new Graph(['y' => $y, 'sum' => $sum]);
        $want = Skein\internal\reference()->compute($g, $in);
        close(flat(cast($want[1], DType::Float32)), flat(cast($in['x'] + $in['r'], DType::Float32)), 0.0, "{$dt->name} sum");
    }
});

t('while_loop, cond, custom_vjp, stop_gradient', function () {
    /* Collatz-like doubling until the sum passes 20: the number of iterations depends on the value; grad() through it (bounded) */
    $x = new Input('x', DType::Float32, [2]);
    $r = Skein\while_loop(fn($c) => Skein\less(Skein\sum($c['v']), 20.0), fn($c) => ['v' => $c['v'] * 2.0, 'n' => $c['n'] + 1],
        ['v' => $x, 'n' => cast(0, DType::Int64)], 16);
    $g = new Graph(['v' => $r['v'], 'n' => $r['n'], 'dx' => Skein\grad(Skein\sum($r['v']), ['x' => $x])['x']]);
    [$v, $n, $dx] = P()->compute($g, ['x' => F([1.0, 2.0])]);
    close(flat($v), [8, 16]);
    check(flat($n) === [3], 'three iterations');
    close(flat($dx), [8, 8]);
    $u = Skein\while_loop(fn($c) => Skein\less(Skein\sum($c['v']), 20.0), fn($c) => ['v' => $c['v'] * 2.0], ['v' => $x]);   /* unbounded: no gradient */
    try { Skein\grad(Skein\sum($u['v']), ['x' => $x]); check(false, 'grad() of an unbounded loop'); } catch (Error $e) { check(str_contains($e->getMessage(), 'max_trips'), $e->getMessage()); }

    /* cond: one Expression or keyed arrays; the operands named or read from outside */
    $p = new Input('p', DType::Float32, []);
    $one = Skein\cond(Skein\less($p, 0.0), fn($o) => $o['a'] * -1.0, fn($o) => Skein\sqrt($o['a']), ['a' => $p]);
    $two = Skein\cond(Skein\less($p, 0.0), fn() => ['s' => $p * 2.0, 'k' => cast(1, DType::Int64)], fn() => ['s' => $p * 3.0, 'k' => cast(2, DType::Int64)]);
    $cg = new Graph(['one' => $one, 's' => $two['s'], 'k' => $two['k'], 'd' => Skein\grad($one, ['p' => $p])['p']]);
    [$o1, $s, $k, $d] = P()->compute($cg, ['p' => F([4.0], [])]);
    close(flat($o1), [2]); close(flat($s), [12]); check(flat($k) === [2], 'false branch'); close(flat($d), [0.25]);
    [$o1, $s, $k, $d] = P()->compute($cg, ['p' => F([-4.0], [])]);
    close(flat($o1), [4]); close(flat($s), [-8]); check(flat($k) === [1], 'true branch'); close(flat($d), [-1]);

    /* custom_vjp: the given gradient (clipped), not the function's; stop_gradient: none */
    $y = new Input('y', DType::Float32, [3]);
    $f = Skein\custom_vjp(fn($a) => $a['y'] * $a['y'], fn($a, $out, $ct) => ['y' => Skein\minimum(Skein\maximum($ct * $a['y'] * 2.0, -1.0), 1.0)], ['y' => $y]);
    $h = Skein\stop_gradient($y * 5.0) * $y;
    $vg = new Graph(['f' => $f, 'df' => Skein\grad(Skein\sum($f), ['y' => $y])['y'], 'dh' => Skein\grad(Skein\sum($h), ['y' => $y])['y']]);
    [$fv, $df, $dh] = P()->compute($vg, ['y' => F([0.25, 3.0, -2.0])]);
    close(flat($fv), [0.0625, 9, 4]);
    close(flat($df), [0.5, 1, -1]);
    close(flat($dh), [1.25, 15, -10]);

    /* regression (round 39): a gradient function that calls the function it differentiates recursed until the process was OOM-killed
     * (12 GB); now an error at a depth no real nesting reaches */
    $self = function ($v) use (&$self) { return Skein\custom_vjp(fn($a) => $a['v'] * 2.0, fn($a, $out, $ct) => ['v' => $self($ct)], ['v' => $v]); };
    try { $self($y); check(false, 'a self-recursive custom_vjp'); } catch (LogicException $e) { check(str_contains($e->getMessage(), 'nested 32 deep'), $e->getMessage()); }
});

t('round 46 API names: one name per concept (flip axis:, nll_loss targets:, linear/conv weight: bias:, transformer_block dropout:, warmupCosine lr:)', function () {
    $x = F([1, 2, 3, 4, 5, 6], [2, 3]);
    close(flat(Skein\flip($x, axis: 1)), [3, 2, 1, 6, 5, 4]);
    $logp = F([-1, -2, -3, -4], [2, 2]);
    close(flat(Skein\nn\nll_loss($logp, target: Skein\cast(F([1, 0]), DType::Int64), reduction: 'none')), [2, 3]);
    close(flat(Skein\nn\affine($x, weight: F([1, 0, 0, 0, 1, 0], [2, 3]), bias: F([10, 20]))), [11, 22, 14, 25]);
    close(flat(Skein\nn\conv1d(F([1, 2, 3], [1, 1, 3]), weight: F([1, 1], [1, 1, 2]), bias: F([1]))), [4, 6]);
    close(flat(Skein\nn\conv2d(F([1, 2, 3, 4], [1, 1, 2, 2]), weight: F([1], [1, 1, 1, 1]), bias: F([0]))), [1, 2, 3, 4]);
    check((new ReflectionFunction('Skein\nn\transformer_block'))->getParameters()[5]->name === 'dropout', 'transformer_block(dropout:)');
    close([Skein\train\Schedule::warmupCosine(lr: 2.0, warmup: 2, steps: 4)->lr(2)], [2]);
});

t('round 47 API names (Frode, on round 46): losses (input:, target:), schedules (steps:, minLr:), Loader(seqLen:), values first in save(); the helpers in internal namespaces', function () {
    $p = F([0.5, 1.5]); $q = F([1.0, 1.0]);
    close(flat(Skein\nn\mse_loss(input: $p, target: $q)), [0.25]);
    close(flat(Skein\nn\l1_loss(input: $p, target: $q, reduction: 'sum')), [1.0]);
    close(flat(Skein\cross_entropy(input: F([0, 0], [1, 2]), target: Skein\cast(F([1]), DType::Int64))), [log(2)]);
    close(flat(Skein\nn\nll_loss(input: F([-1, -2], [1, 2]), target: Skein\cast(F([1]), DType::Int64))), [2]);
    close([Skein\train\Schedule::cosine(lr: 1.0, steps: 10, minLr: 0.5)->lr(10), Skein\train\Schedule::warmupCosine(lr: 1.0, warmup: 0, steps: 4, minLr: 0.3)->lr(4),
        Skein\train\Schedule::linear(lr: 1.0, startFactor: 0.5, endFactor: 1.0, steps: 2)->lr(1)], [0.5, 0.3, 0.75]);
    check((new Skein\data\Loader(Skein\data\Tokens::fromIds([[1, 2, 3, 4, 5]]), seqLen: 2))->seqLen === 2, 'Loader(seqLen:)');
    $dir = sys_get_temp_dir() . '/skein-r47-' . getmypid();
    @mkdir($dir);
    Skein\safetensors\save(['a' => F([1, 2])], "$dir/a.safetensors");
    close(flat(Skein\safetensors\open("$dir/a.safetensors")->get('a')), [1, 2]);
    unlink("$dir/a.safetensors"); rmdir($dir);
    foreach (['Skein\nn\pool2d', 'Skein\nn\reduce_loss', 'Skein\reduced_count', 'Skein\stand_ins', 'Skein\scan_shifted', 'Skein\models\config', 'Skein\models\greedy_agrees', 'Skein\gguf\export_llama'] as $f)
        check(!function_exists($f), "$f is not public");
    foreach (['Skein\nn\internal\pool2d', 'Skein\internal\scan_shifted', 'Skein\models\internal\greedy_agrees'] as $f) check(function_exists($f), "$f");
});

t('round 56 misuse (tools/fuzz/misuse.php): take_along_axis() out of range, abs() of unsigned, floor() of infinities, argmax() and argmin() of NaN', function () {
    $a = F([1, 2, 3, 4, 5, 6], [2, 3]);
    // in range (the first version of the out-of-range check called Skein\max() for PHP's max(): every call failed)
    close(flat(Skein\take_along_axis($a, I([2, 0, -1, 1], [2, 2]), 1)), [3, 1, 6, 5]);
    // out of range: an index of another row was picked (a silent wrong answer); now an index take() refuses
    foreach ([[3, 0, 0, 0], [0, -4, 0, 0]] as $ix) {
        try { flat(Skein\take_along_axis($a, I($ix, [2, 2]), 1)); check(false, 'take_along_axis() out of range: no error for ' . json_encode($ix)); }
        catch (RuntimeException $e) { if (str_starts_with($e->getMessage(), 'take_along_axis() out of range: no error')) throw $e; }
        catch (Throwable) {}
    }
    // abs() of UInt8: max(x, -x) of a wrapped -x was not |x|
    $u = Buffers\Buffer::fromString(pack('C*', 8, 200, 0))->view(DType::UInt8, [3]);
    close(flat(abs($u)), [8, 200, 0]);
    close(flat(Skein\floor(F([INF, -INF, -1.5, 2.5]))), [INF, -INF, -2, 2]);
    $n = F([1, NAN, 3, NAN, -2], [5]);
    close(flat(argmax($n)), [1]);   // the first NaN (NumPy's, torch's)
    close(flat(Skein\argmin($n)), [1]);
    close(flat(argmax(F([1, 3, 3, -2]))), [1]);
});
