<?php
use Buffers\{DType, Tensor};
use Skein\{Graph, Input};
use function Skein\{abs, mean, min, minimum, rsqrt, log1p, rms_norm, layer_norm, silu, gelu, softplus, l2_normalize, softmax, log_softmax, argmax, repeat_interleave, tril_mask, cast};

t('mean, abs, min, minimum, rsqrt, log1p', function () {
    $x = F([1, -2, 3, 4, 5, -6], [2, 3]);
    close(flat(mean($x, 1)), [2 / 3, 1]);
    close(flat(mean($x, null)), [5 / 6]);
    close(flat(abs($x)), [1, 2, 3, 4, 5, 6]);
    close(flat(min($x, 1)), [-2, -6]);
    close(flat(minimum($x, 0.0)), [0, -2, 0, 0, 0, -6]);
    check(minimum($x, 0.0)->dtype === DType::Float32 && minimum(1, $x)->dtype === DType::Float32, 'minimum() with a PHP number keeps the dtype (was Float64)');
    close(flat(rsqrt(F([4.0, 16.0]))), [0.5, 0.25]);
    close(flat(log1p(F([0.0, 1.0]))), [0, log(2)]);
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
    [$y] = $g->compute(['x' => F([1, 2, 3, 4, 4, 3, 2, 1], [2, 4])]);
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
    $mask = Skein\tril_mask(2, 3, 1);                     // query i sees keys <= i + 1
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
        $S = $S->compute();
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
    t("attention_kv ($T token" . ($T > 1 ? 's' : '') . "): the decomposition equals cache_set + attention; the fused kernel equals it, in place", function () use ($T) {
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
        $mask = Skein\less(Skein\iota(2, 1, $MAX), Skein\reshape($positions, [$T, 1]) + 1);
        $want = flat(Skein\reshape(Skein\permute_dims(Skein\attention($q4, $kc, $vc, $mask), [0, 2, 1, 3]), [1, $T, $H * $D]));
        $ref = $g->withBackend('reference')->compute($in);
        close(flat($ref[0]), $want, 1e-5, 'output');
        close(flat($ref[1]), flat($kc), 1e-6, 'key cache');
        if (!isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
        $ort = $g->withBackend('onnxruntime');
        $got = $ort->compute($in);
        close(flat($got[0]), $want, 1e-5, 'fused output');
        $kcT = $rnd([1, $Hk, $MAX, $D]); $vcT = $rnd([1, $Hk, $MAX, $D]);
        mt_srand(11); $rnd2 = fn(array $shape) => F(array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, array_product($shape))), $shape);
        $rnd2([1, $T, $H * $D]); $rnd2([1, $T, $Hk * $D]); $rnd2([1, $T, $Hk * $D]);
        $kcT = $rnd2([1, $Hk, $MAX, $D]); $vcT = $rnd2([1, $Hk, $MAX, $D]);
        $o2 = new Buffers\Buffer(4 * $T * $H * $D);
        $ort->computeInto(['o' => $o2->view(DType::Float32, [1, $T, $H * $D]), 'kc' => $kcT, 'vc' => $vcT], ['q' => $in['q'], 'k' => $in['k'], 'v' => $in['v'], 'kc' => $kcT, 'vc' => $vcT, 'pos' => $in['pos']]);
        close(flat($o2->view(DType::Float32, [1, $T, $H * $D])), $want, 1e-5, 'in place output');
        close(flat($kcT), flat($kc), 1e-6, 'key cache written in place');
        close(flat($vcT), flat($vc), 1e-6, 'value cache written in place');
    });
}

t('rms_norm: the kernel of onnxruntime (the plugin\'s RmsNorm, or SimplifiedLayerNormalization) equals the decomposition (the reference backend); Qwen (1 + w) and Llama (cast before the scale) forms, Float32 and Float16', function () {
    mt_srand(5);
    $vals = fn($n) => array_map(fn() => mt_rand(-2000, 2000) / 500, range(1, $n));
    foreach ([DType::Float32, DType::Float16] as $dt) {
        foreach ([[false, false], [true, false], [false, true]] as [$offset, $before]) {
            $x = Skein\cast(F($vals(3 * 64), [1, 3, 64]), $dt)->compute();
            $w = F($vals(64), [64]);
            $xi = new Skein\Input('x', $dt, [1, 3, 64]);
            $fused = new Skein\Graph(['y' => Skein\rms_norm($xi, $w, 1e-6, $offset, $before)]);
            $want = flat(Skein\cast($fused->withBackend('reference')->compute(['x' => $x])[0], DType::Float32));
            if (!isset(Skein\backends()['onnxruntime'])) { continue; }
            // Float32 and the Qwen form: the same arithmetic; the Llama form in Float16 rounds the normalised value where ONNX Runtime's kernel does it a little differently (2 ulp)
            $tol = $dt === DType::Float16 && $before ? 8e-3 : 2e-6;
            close(flat(Skein\cast($fused->withBackend('onnxruntime', ['require_kernels' => true])->compute(['x' => $x])[0], DType::Float32)), $want, $tol, "onnxruntime {$dt->name} offset=$offset before=$before");
        }
    }
});

/* one decode step of a gated delta rule layer as Qwen3.5 writes it: the gates from the raw a, b (or g and beta as given), the rule, the gated RMSNorm
 * of its output rounded to the model's dtype. The onnxruntime plugin runs all of it as one kernel (a fusion it finds in the program) */
function gdr_layer(array $I, Tensor $w, DType $dt, ?array $raw = null): array
{
    $f = DType::Float32;
    [$g, $beta] = $raw === null ? [$I['g'], $I['beta']]
        : [Skein\neg(Skein\exp($raw['A_log'])) * Skein\softplus(cast($I['a'], $f) + $raw['dt_bias']), cast(Skein\sigmoid($I['b']), $f)];
    [$o, $s] = Skein\gated_delta_rule($I['q'], $I['k'], $I['v'], $g, $beta, $I['s']);
    return [cast(rms_norm($o, $w, 1e-6) * silu(cast($I['z'], $f)), $dt), $s];
}

t('gated delta rule decode step (the plugin\'s fused kernel on onnxruntime, CPU and CUDA) equals the decomposition on the reference backend; key heads grouped, gated norm, raw gates, Float32 and Float16', function () {
    if (!isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
    mt_srand(11);
    $rnd = fn(array $shape, float $sc = 1.0) => F(array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * 2 * $sc, range(1, array_product($shape))), $shape);
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $providers = [['cpu']];
    if (in_array('cuda:0', Skein\backends()['onnxruntime'], true)) $providers[] = ['cuda', 'cpu'];
    foreach ([[DType::Float32, false], [DType::Float16, false], [DType::Float16, true]] as [$dt, $rawGates]) {
        [$B, $Hk, $Hv, $dk, $dv] = $rawGates ? [1, 2, 4, 32, 32] : [1, 2, 6, 64, 32];
        $in = ['q' => cast($rnd([$B, 1, $Hk, $dk]), $dt)->compute(), 'k' => cast($rnd([$B, 1, $Hk, $dk]), $dt)->compute(), 'v' => cast($rnd([$B, 1, $Hv, $dv]), $dt)->compute(),
            's' => $rnd([$B, $Hv, $dk, $dv], 0.3), 'z' => cast($rnd([$B, 1, $Hv, $dv], 2), $dt)->compute()];
        $in += $rawGates ? ['a' => cast($rnd([$B, 1, $Hv], 3), $dt)->compute(), 'b' => cast($rnd([$B, 1, $Hv], 3), $dt)->compute()] : ['g' => $rnd([$B, 1, $Hv], 0.5), 'beta' => $rnd([$B, 1, $Hv], 0.5)];
        $I = [];
        foreach ($in as $n => $t) $I[$n] = new Input($n, $t->dtype, $t->shape->toArray());
        [$y, $s] = gdr_layer($I, $rnd([$dv]), $dt, $rawGates ? ['A_log' => $rnd([$Hv]), 'dt_bias' => $rnd([$Hv])] : null);
        $g = new Graph(['y' => $y, 's' => $s]);
        $want = $g->withBackend('reference')->compute($in);
        foreach ($providers as $p) {
            $got = $g->withBackend('onnxruntime', ['providers' => $p, 'require_kernels' => true])->compute($in);
            // Float32 throughout: sums in another order (1e-6); a Float16 result: one Float16 step at most
            close(flat(cast($host($got[0]), DType::Float32)), flat(cast($want[0], DType::Float32)), $dt === DType::Float16 ? 2e-3 : 1e-5, "{$dt->name} raw=" . (int)$rawGates . " {$p[0]} y");
            close(flat($host($got[1])), flat($want[1]), 1e-6, "{$dt->name} raw=" . (int)$rawGates . " {$p[0]} state");
        }
    }
});

t('causal_conv1d: one token, the plugin\'s kernel on onnxruntime equals the decomposition; T tokens equal T single steps', function () {
    mt_srand(5);
    $rnd = fn(array $shape, float $sc = 1.0) => F(array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * 2 * $sc, range(1, array_product($shape))), $shape);
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    [$B, $C, $K] = [1, 64, 4];
    $w = $rnd([$C, $K]);
    // T tokens at once equal the steps one after the other (the same products and sums)
    $x3 = $rnd([$B, 3, $C], 2); $s0 = $rnd([$B, $C, $K - 1], 2);
    [$y3, $n3] = Skein\causal_conv1d($x3, $s0, $w, true);
    $st = $s0; $ys = [];
    for ($t = 0; $t < 3; $t++) { [$yt, $st] = Skein\causal_conv1d(Skein\slice($x3, [[null, null], [$t, $t + 1]]), $st, $w, true); $ys = array_merge($ys, flat($yt)); $st = $st->compute(); }
    close(flat($y3), $ys, 1e-6, 'T tokens y');
    close(flat($n3), flat($st), 0.0, 'T tokens state');
    if (!isset(Skein\backends()['onnxruntime'])) { echo "     (skipped: no onnxruntime backend)\n"; return; }
    $providers = [['cpu']];
    if (in_array('cuda:0', Skein\backends()['onnxruntime'], true)) $providers[] = ['cuda', 'cpu'];
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['x' => cast($rnd([$B, 1, $C], 2), $dt)->compute(), 's' => cast($rnd([$B, $C, $K - 1], 2), $dt)->compute()];
        [$y, $ns] = Skein\causal_conv1d(new Input('x', $dt, [$B, 1, $C]), new Input('s', $dt, [$B, $C, $K - 1]), cast($w, $dt)->compute(), true);
        $g = new Graph(['y' => $y, 'ns' => $ns]);
        $want = $g->withBackend('reference')->compute($in);
        foreach ($providers as $p) {
            $got = $g->withBackend('onnxruntime', ['providers' => $p, 'require_kernels' => true])->compute($in);
            // the products and sums are rounded as in the decomposition; silu in Float16 as ONNX Runtime computes it: one Float16 step at most
            close(flat(cast($host($got[0]), DType::Float32)), flat(cast($want[0], DType::Float32)), $dt === DType::Float16 ? 4e-3 : 1e-6, "conv {$dt->name} {$p[0]} y");
            close(flat(cast($host($got[1]), DType::Float32)), flat(cast($want[1], DType::Float32)), 0.0, "conv {$dt->name} {$p[0]} state");
        }
    }
});

t('add_rms_norm: rms_norm(x + r) and x + r; the plugin\'s AddRmsNorm on onnxruntime (a fusion of the add and the norm) equals the decomposition', function () {
    mt_srand(9);
    $vals = fn($n) => array_map(fn() => mt_rand(-2000, 2000) / 500, range(1, $n));
    $host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    $providers = isset(Skein\backends()['onnxruntime']) ? [['cpu']] : [];
    if ($providers && in_array('cuda:0', Skein\backends()['onnxruntime'], true)) $providers[] = ['cuda', 'cpu'];
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['x' => cast(F($vals(3 * 96), [1, 3, 96]), $dt)->compute(), 'r' => cast(F($vals(3 * 96), [1, 3, 96]), $dt)->compute()];
        [$y, $sum] = Skein\add_rms_norm(new Input('x', $dt, [1, 3, 96]), new Input('r', $dt, [1, 3, 96]), F($vals(96), [96]), 1e-6, true);
        $g = new Graph(['y' => $y, 'sum' => $sum]);
        $want = $g->withBackend('reference')->compute($in);
        close(flat(cast($want[1], DType::Float32)), flat(cast($in['x'] + $in['r'], DType::Float32)), 0.0, "{$dt->name} sum");
        foreach ($providers as $p) {
            $got = $g->withBackend('onnxruntime', ['providers' => $p])->compute($in);
            close(flat(cast($host($got[1]), DType::Float32)), flat(cast($want[1], DType::Float32)), 0.0, "{$dt->name} {$p[0]} sum");
            close(flat(cast($host($got[0]), DType::Float32)), flat(cast($want[0], DType::Float32)), $dt === DType::Float16 ? 8e-3 : 4e-6, "{$dt->name} {$p[0]} norm");
        }
    }
});

t('while_loop, cond, custom_vjp, stop_gradient', function () {
    /* Collatz-like doubling until the sum passes 20: the number of iterations depends on the value; grad() through it (bounded) */
    $x = new Input('x', DType::Float32, [2]);
    $r = Skein\while_loop(fn($c) => Skein\less(Skein\sum($c['v']), 20.0), fn($c) => ['v' => $c['v'] * 2.0, 'n' => $c['n'] + 1],
        ['v' => $x, 'n' => cast(0, DType::Int64)], 16);
    $g = new Graph(['v' => $r['v'], 'n' => $r['n'], 'dx' => Skein\grad(Skein\sum($r['v']), ['x' => $x])['x']]);
    [$v, $n, $dx] = $g->compute(['x' => F([1.0, 2.0])]);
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
    [$o1, $s, $k, $d] = $cg->compute(['p' => F([4.0], [])]);
    close(flat($o1), [2]); close(flat($s), [12]); check(flat($k) === [2], 'false branch'); close(flat($d), [0.25]);
    [$o1, $s, $k, $d] = $cg->compute(['p' => F([-4.0], [])]);
    close(flat($o1), [4]); close(flat($s), [-8]); check(flat($k) === [1], 'true branch'); close(flat($d), [-1]);

    /* custom_vjp: the given gradient (clipped), not the function's; stop_gradient: none */
    $y = new Input('y', DType::Float32, [3]);
    $f = Skein\custom_vjp(fn($a) => $a['y'] * $a['y'], fn($a, $out, $ct) => ['y' => Skein\minimum(Skein\maximum($ct * $a['y'] * 2.0, -1.0), 1.0)], ['y' => $y]);
    $h = Skein\stop_gradient($y * 5.0) * $y;
    $vg = new Graph(['f' => $f, 'df' => Skein\grad(Skein\sum($f), ['y' => $y])['y'], 'dh' => Skein\grad(Skein\sum($h), ['y' => $y])['y']]);
    [$fv, $df, $dh] = $vg->compute(['y' => F([0.25, 3.0, -2.0])]);
    close(flat($fv), [0.0625, 9, 4]);
    close(flat($df), [0.5, 1, -1]);
    close(flat($dh), [1.25, 15, -10]);
});
