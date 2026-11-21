<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input};

use Skein\{Abs, AddRmsNorm, Argmax, Argmin, Attention, AttentionKv, CacheSet, CacheSetChunk, Cast, CausalConv1d, Cond, CrossEntropy, Cumprod, Cumsum, CustomVjp, Einsum, Elu, Flip, Floor, GatedDeltaRule, Gelu, Iota, L2Normalize, LayerNorm, LeakyRelu, Less, Log1p, LogSoftmax, LogSumExp, LogicalNot, Maximum, Mean, Min, Minimum, Permute, Relu, RepeatInterleave, Reshape, RmsNorm, RopeCosSin, RopeTables, Round, Rsqrt, Silu, Slice, Softmax, Softplus, Sort, Sqrt, StopGradient, Sum, TakeAlongAxis, TrilMask, WhileLoop};
use Skein\nn\functional\{Affine, Conv1d, Conv2d, L1Loss, MaxPool2d, MseLoss, NllLoss};
use Skein\linalg\{Cholesky, Det, Eigvalsh, Svdvals};
use Skein\fft\{Fft, Irfft, Rfft};
t('mean, abs, min, minimum, rsqrt, log1p', function () {
    $x = F([1, -2, 3, 4, 5, -6], [2, 3]);
    close(flat(new Mean($x, 1)), [2 / 3, 1]);
    close(flat(new Mean($x, null)), [5 / 6]);
    close(flat(new Mean(F([2.5], []), null)), [2.5]);   // a 0-d tensor: was 'Index 0 is out of range' (range(0, -1) is [0, -1])
    close(flat(new Abs($x)), [1, 2, 3, 4, 5, 6]);
    close(flat(new Min($x, 1)), [-2, -6]);
    close(flat(new Minimum($x, 0.0)), [0, -2, 0, 0, 0, -6]);
    check((new Minimum($x, 0.0))->dtype === DType::Float32 && (new Minimum(1, $x))->dtype === DType::Float32, 'minimum() with a PHP number keeps the dtype (was Float64)');
    close(flat(new Rsqrt(F([4.0, 16.0]))), [0.5, 0.25]);
    close(flat(new Log1p(F([0.0, 1.0]))), [0, log(2)]);
});

t('round 38 compositions (each checked against torch on every backend by tools/diffops): einsum, cumsum, sort, take_along_axis, round, logsumexp, max_pool2d', function () {
    $a = F([1, 2, 3, 4, 5, 6], [2, 3]);
    $b = F([1, 0, 2, 1, 0, 3], [3, 2]);
    close(flat(new Einsum('ij,jk->ik', $a, $b)), [5, 11, 14, 23]);
    close(flat(new Einsum('ij->j', $a)), [5, 7, 9]);
    close(flat(new Einsum('i,j', F([1, 2]), F([3, 4, 5]))), [3, 4, 5, 6, 8, 10]);
    close(flat(new Cumsum($a, 1)), [1, 3, 6, 4, 9, 15]);
    close(flat(new Cumprod(F([1, 2, 3, 4, 5]), 0)), [1, 2, 6, 24, 120]);
    $sorted = new Sort(F([3, 1, 2, 1]), -1); [$v, $i] = [$sorted->values, $sorted->indices];
    close(flat($v), [1, 1, 2, 3]);
    close(flat($i), [1, 3, 2, 0]);   // (stable)
    close(flat(new TakeAlongAxis($a, new Cast(F([2, 0, -1, 1], [2, 2]), DType::Int64), 1)), [3, 1, 6, 5]);   // (the bug of the first version: strides multiplied twice)
    close(flat(new Round(F([0.5, 1.5, 2.5, -0.5, -1.5, 0.49]))), [0, 2, 2, 0, -2, 0]);
    close(flat(new LogSumExp(F([1000, 1000]))), [1000 + log(2)]);
    close(flat(new MaxPool2d(F(range(1, 16), [1, 1, 4, 4]), 2)), [6, 8, 14, 16]);
});

t('round 39: linear algebra and Fourier transforms (each checked against torch on every backend by tools/diffops); einsum diagonals and "..."', function () {
    $a = F([4, 2, 0.6, 2, 5, 1, 0.6, 1, 3], [3, 3]);
    close(flat(new Cholesky($a)), [2, 0, 0, 1, 2, 0, 0.3, 0.35, 1.66958], 1e-4);
    close(flat(new Det($a)), [44.6], 1e-4);
    close(flat(new Eigvalsh($a)), [2.37247, 2.72251, 6.90502], 1e-4);
    close(flat(new Svdvals(F([1, 2, 3, 4, 5, 6], [3, 2]))), [9.52552, 0.51430], 1e-4);
    /* the gradient of det at a singular matrix: the cofactors (through LU it was wrong for a zero pivot before the last; torch gives zeros) */
    $s = new Skein\Input('s', DType::Float32, [3, 3]);
    [$g] = Skein\grad(new Det($s), [$s]);
    close(flat(P()->compute($g, ['s' => F([1, 0, 2, 3, 0, 1, 2, 0, 5], [3, 3])])), [0, -13, 0, 0, 1, 0, 0, 5, 0], 1e-4);
    $f = new Fft(F([1, 2, 3, 4])); [$re, $im] = [$f->real, $f->imag];
    close(flat($re), [10, -2, -2, -2]);
    close(flat($im), [0, 2, 0, -2]);
    $rf = new Rfft(F([1, 2, 3, 4, 5]));
    close(flat(new Irfft($rf->real, $rf->imag, n: 5)), [1, 2, 3, 4, 5], 1e-5);
    close(flat(new Einsum('ii', F([1, 2, 3, 4], [2, 2]))), [5]);
    close(flat(new Einsum('...ij,...jk->...ik', F([1, 2, 3, 4], [1, 2, 2]), F([1, 0, 0, 1], [2, 2]))), [1, 2, 3, 4]);
});

t('rms_norm: Llama and Qwen3.5 conventions', function () {
    $x = F([1, 2, 3, 4], [1, 4]);
    $w = F([0.5, 1, 1.5, 2], [4]);
    $r = 1 / sqrt((1 + 4 + 9 + 16) / 4 + 1e-6);
    close(flat(new RmsNorm($x, $w, 1e-6)), array_map(fn($v, $ww) => $v * $r * $ww, [1, 2, 3, 4], [0.5, 1, 1.5, 2]));
    close(flat(new RmsNorm($x, $w, 1e-6, offset: true)), array_map(fn($v, $ww) => $v * $r * (1 + $ww), [1, 2, 3, 4], [0.5, 1, 1.5, 2]));
});

t('layer_norm', function () {
    $x = F([1, 2, 3, 6], [1, 4]);
    $mu = 3.0;
    $var = ((4 + 1 + 0 + 9) / 4);
    $s = 1 / sqrt($var + 1e-5);
    close(flat(new LayerNorm($x, F([1, 1, 1, 1]), F([0, 0, 0, 1]))), [(1 - $mu) * $s, (2 - $mu) * $s, 0, (6 - $mu) * $s + 1]);
});

t('silu, gelu, softplus, l2_normalize', function () {
    $v = [-3.0, -0.5, 0.0, 0.5, 3.0, 30.0];
    close(flat(new Silu(F($v))), array_map(fn($x) => $x / (1 + exp(-$x)), $v), 1e-5);
    $erf = function (float $x): float { // Abramowitz-Stegun is too coarse: series
        $s = 0.0; $t = $x; for ($n = 0; $n < 60; $n++) { $s += $t / (2 * $n + 1); $t *= -$x * $x / ($n + 1); } return 2 / sqrt(M_PI) * $s; };
    close(flat(new Gelu(F($v))), array_map(fn($x) => 0.5 * $x * (1 + $erf($x / sqrt(2))), array_slice($v, 0, 5)) + [5 => 30.0], 1e-4);
    close(flat(new Gelu(F([0.5, -1.0]), true)), [0.5 * 0.5 * (1 + tanh(0.7978845608 * (0.5 + 0.044715 * 0.125))), 0.5 * -1 * (1 + tanh(0.7978845608 * (-1 - 0.044715)))], 1e-5);
    close(flat(new Softplus(F($v))), array_map(fn($x) => $x > 20 ? $x : log(1 + exp($x)), $v), 1e-5);
    close(flat(new L2Normalize(F([3, 4]), -1, 0.0)), [0.6, 0.8]);
});

t('relu, leaky_relu, elu (PyTorch\'s formulas)', function () {
    $v = [-3.0, -0.5, 0.0, 0.5, 3.0];
    close(flat(new Relu(F($v))), [0, 0, 0, 0.5, 3]);
    close(flat(new LeakyRelu(F($v))), [-0.03, -0.005, 0, 0.5, 3], 1e-6);
    close(flat(new LeakyRelu(F($v), 0.2)), [-0.6, -0.1, 0, 0.5, 3], 1e-6);
    close(flat(new Elu(F($v))), array_map(fn($x) => $x > 0 ? $x : exp($x) - 1, $v), 1e-6);
    close(flat(new Elu(F([-2.0, 30.0]), 0.5)), [0.5 * (exp(-2) - 1), 30], 1e-6);   // a large x: exp() of the positive side is never computed into the result
});

t('softmax, log_softmax, argmax', function () {
    $x = F([1, 2, 3, 1, 1, 1], [2, 3]);
    $e = [exp(1), exp(2), exp(3)];
    $s = array_sum($e);
    close(flat(new Softmax($x)), [$e[0] / $s, $e[1] / $s, $e[2] / $s, 1 / 3, 1 / 3, 1 / 3]);
    close(flat(new LogSoftmax($x)), [log($e[0] / $s), log($e[1] / $s), log($e[2] / $s), log(1 / 3), log(1 / 3), log(1 / 3)], 1e-5);
    check(flat(new Argmax($x)) === [2, 0], 'argmax: ' . json_encode(flat(new Argmax($x))));
    check(flat(new Argmax(F([5, 5, 1]))) === [0]);
});

t('round 84: argmax over several long rows on every ggml device, with NaN and infinities (the plugin finds the first largest in two passes, the NaN rows through IsNan; round 84 made both cheaper): the first NaN of a row with one, the first of tied infinities, 0 for a row of -inf or of NaN, the reference backend\'s indices', function () {
    if (!isset(Skein\backends()['ggml'])) { echo "     (skipped: no ggml backend)\n"; return; }
    foreach ([4096, 1000] as $n) {   // (4096: in parts of 1024; 1000: one pass)
        mt_srand(3);
        $rnd = function () use ($n) { $v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax(); return $v; };
        $rows = [];
        $v = $rnd(); $v[10] = 5.0; $v[700] = NAN; $rows[] = $v;               // NaN after the largest: the NaN
        $v = $rnd(); $v[5] = NAN; $v[900] = 5.0; $v[950] = NAN; $rows[] = $v;  // the first NaN
        $v = $rnd(); $v[300] = INF; $v[20] = -INF; $v[800] = INF; $rows[] = $v; // tied +inf: the first
        $rows[] = array_fill(0, $n, -INF);                                      // every value the largest: 0
        $v = array_fill(0, $n, -INF); $v[$n - 1] = -3.0; $rows[] = $v;          // the one finite value
        $rows[] = array_fill(0, $n, NAN);                                       // NaN everywhere: 0
        $v = $rnd(); $v[123] = 2.0; $v[$n - 2] = 2.0; $rows[] = $v;             // a tie: the first
        $rows[] = $rnd();
        $want = [];
        foreach ($rows as $r) {
            $i = -1; foreach ($r as $k => $x) if (is_nan($x)) { $i = $k; break; }
            if ($i < 0) { $m = max($r); $i = array_search($m, $r, true); }
            $want[] = $i;
        }
        $x = F(array_merge(...$rows), [count($rows), $n]);
        $g = new Graph(['i' => new Argmax(new Input('x', DType::Float32, [count($rows), $n]))]);
        $ref = (new Skein\Project(backend: 'reference'))->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
        check($ref === $want, "reference, $n: " . json_encode($ref) . ' want ' . json_encode($want));
        foreach (Skein\backends()['ggml'] as $d) {
            if (str_starts_with($d, 'ggml-rpc')) continue;
            $got = (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
            check($got === $want, "$d, $n: " . json_encode($got) . ' want ' . json_encode($want));
        }
        // (round 85: ggml-cuda finds these in the same pass as x's argmax, the Bool constant read at run time) the first value that is not NaN, and
        // the first NaN, as argmax of cast(equal(cast(equal(x, x), Bool), k)); 0 where there is none
        foreach ([true => 'not NaN', false => 'NaN'] as $k => $what) {
            $wk = [];
            foreach ($rows as $r) { $i = 0; foreach ($r as $j => $v) if (!is_nan($v) === (bool)$k) { $i = $j; break; } $wk[] = $i; }
            $xi = new Input('x', DType::Float32, [count($rows), $n]);
            $gk = new Graph(['i' => new Argmax(new Cast(new Skein\Equal(new Cast(new Skein\Equal($xi, $xi), DType::Bool), (bool)$k), DType::Float32))]);
            foreach (Skein\backends()['ggml'] as $d) {
                if (str_starts_with($d, 'ggml-rpc')) continue;
                $got = (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($gk, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
                check($got === $wk, "$d, $n, the first $what: " . json_encode($got) . ' want ' . json_encode($wk));
            }
        }
        // near misses the ggml-cuda kernel must not claim (round 85): equal(x, y) of another tensor, and k an input rather than a constant; the
        // decomposition's answer (the reference backend's) on every device
        $yv = $rows; $yv[0][3] = NAN; $yv[2] = $yv[1];
        $y = F(array_merge(...$yv), [count($rows), $n]);
        $xi = new Input('x', DType::Float32, [count($rows), $n]); $yi = new Input('y', DType::Float32, [count($rows), $n]); $ki = new Input('k', DType::Bool, []);
        $near = [
            'equal(x, y)' => [new Graph(['i' => new Argmax(new Cast(new Skein\Equal(new Cast(new Skein\Equal($xi, $yi), DType::Bool), false), DType::Float32))]), ['x' => $x, 'y' => $y]],
            'k an input' => [new Graph(['i' => new Argmax(new Cast(new Skein\Equal(new Cast(new Skein\Equal($xi, $xi), DType::Bool), $ki), DType::Float32))]), ['x' => $x, 'k' => Buffers\Buffer::fromString("\0")->view(DType::Bool, [])]],
        ];
        foreach ($near as $what => [$gn, $inn]) {
            $want2 = (new Skein\Project(backend: 'reference'))->compute($gn, $inn)[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
            foreach (Skein\backends()['ggml'] as $d) {
                if (str_starts_with($d, 'ggml-rpc')) continue;
                $got = (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($gn, $inn)[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
                check($got === $want2, "$d, $n, near miss $what: " . json_encode($got) . ' want ' . json_encode($want2));
            }
        }
    }
});

t('repeat_interleave, tril_mask', function () {
    $x = F([1, 2, 3, 4, 5, 6], [2, 3]);
    close(flat(new RepeatInterleave($x, 2, 0)), [1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6]);
    close(flat(new RepeatInterleave($x, 2, 1)), [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6]);
    check(array_map('intval', flat(new TrilMask(3, 3))) === [1, 0, 0, 1, 1, 0, 1, 1, 1]);
});

t('norms in a graph with symbolic inputs agree with eager values', function () {
    $x = new Input('x', DType::Float32, [null, 4]);
    $g = new Graph(['y' => new Softmax(new RmsNorm($x, F([1, 1, 1, 1]), 1e-6))]);
    [$y] = P()->compute($g, ['x' => F([1, 2, 3, 4, 4, 3, 2, 1], [2, 4])]);
    $a = flat($y);
    close([array_sum(array_slice($a, 0, 4)), array_sum(array_slice($a, 4, 4))], [1, 1]);
});

t('rope: cos/sin tables, full and partial rotary, the interleaved (pairs) form', function () {
    $inv = Skein\rope_inv_freq(4, 10000.0);
    close(flat($inv), [1.0, 0.01]);
    $cs = new RopeCosSin(I([0, 3]), $inv); [$c, $s] = [$cs->cos, $cs->sin];
    $a = [3 * 1.0, 3 * 0.01];
    close(flat($c), [1, 1, 1, 1, cos($a[0]), cos($a[1]), cos($a[0]), cos($a[1])]);
    $x = F([1, 2, 3, 4, 5, 6], [1, 6]);
    $cs = new RopeCosSin(I([3]), $inv); [$c, $s] = [$cs->cos, $cs->sin];
    $full = flat(new RopeTables(F([1, 2, 3, 4], [1, 4]), $c, $s));
    $cc = [cos($a[0]), cos($a[1]), cos($a[0]), cos($a[1])]; $ss = [sin($a[0]), sin($a[1]), sin($a[0]), sin($a[1])];
    close($full, [1 * $cc[0] + -3 * $ss[0], 2 * $cc[1] + -4 * $ss[1], 3 * $cc[2] + 1 * $ss[2], 4 * $cc[3] + 2 * $ss[3]], 1e-5);
    $part = flat(new RopeTables($x, $c, $s, 4));
    close(array_slice($part, 4), [5, 6]);
    close(array_slice($part, 0, 4), $full, 1e-6);
    // interleaved: the pairs (x0, x1), (x2, x3) rotate by the angles of their frequency (the tables repeat each frequency twice in a row)
    $ci = F([cos($a[0]), cos($a[0]), cos($a[1]), cos($a[1])], [1, 4]); $si = F([sin($a[0]), sin($a[0]), sin($a[1]), sin($a[1])], [1, 4]);
    close(flat(new RopeTables(F([1, 2, 3, 4], [1, 4]), $ci, $si, 0, true)), [1 * cos($a[0]) - 2 * sin($a[0]), 2 * cos($a[0]) + 1 * sin($a[0]), 3 * cos($a[1]) - 4 * sin($a[1]), 4 * cos($a[1]) + 3 * sin($a[1])], 1e-5);
});

t('attention: GQA agrees with a direct computation; causal mask; cache_set', function () {
    // 2 query heads share 1 kv head; Tq = 2, S = 3, D = 2
    $q = F([1, 0, 0, 1, 1, 1, -1, 1], [1, 2, 2, 2]);      // [B=1, Hq=2, Tq=2, D=2]
    $k = F([1, 0, 0, 1, 1, 1], [1, 1, 3, 2]);
    $v = F([1, 2, 3, 4, 5, 6], [1, 1, 3, 2]);
    $mask = new LogicalNot(new TrilMask(2, 3, 1));  // masked: query i may not look at the keys > i + 1
    $got = flat(new Attention($q, $k, $v, $mask));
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
    close(flat(new CacheSet($c, F([7, 8], [1, 1, 1, 2]), I([1]))), [0, 0, 7, 8, 0, 0]);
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
    $gdr = new GatedDeltaRule($q, $k, $v, $g, $beta, $s0); [$o, $sT] = [$gdr->o, $gdr->state];
    $S = $s0; $want = [];
    for ($i = 0; $i < $T; $i++) {
        $sl = fn($x, $nd) => new Slice($x, array_merge([[null, null]], [[$i, $i + 1]], array_fill(0, $nd - 2, [null, null])));
        $step = new GatedDeltaRule($sl($q, 4), $sl($k, 4), $sl($v, 4), $sl($g, 3), $sl($beta, 3), $S); [$oi, $S] = [$step->o, $step->state];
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
    close(flat(new CacheSetChunk($c, $new, I([1, 3]))), [1, 1, 9, 9, 3, 3, 8, 8]);
    close(flat(new CacheSetChunk($c, F([7, 7], [1, 1, 1, 2]), I([0]))), [7, 7, 2, 2, 3, 3, 4, 4]);
});

foreach ([1, 3] as $T) {
    t("attention_kv ($T token" . ($T > 1 ? 's' : '') . "): the decomposition equals cache_set + attention", function () use ($T) {
        [$H, $Hk, $D, $MAX, $pos] = [4, 2, 8, 16, 5];
        mt_srand(11);
        $rnd = fn(array $shape) => F(array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, array_product($shape))), $shape);
        $in = ['q' => $rnd([1, $T, $H * $D]), 'k' => $rnd([1, $T, $Hk * $D]), 'v' => $rnd([1, $T, $Hk * $D]), 'kc' => $rnd([1, $Hk, $MAX, $D]), 'vc' => $rnd([1, $Hk, $MAX, $D]), 'pos' => I([$pos])];
        $x = fn(string $n, array $shape, DType $dt = DType::Float32) => new Input($n, $dt, $shape);
        $akv = new AttentionKv($x('q', [1, $T, $H * $D]), $x('k', [1, $T, $Hk * $D]), $x('v', [1, $T, $Hk * $D]), $x('kc', [1, $Hk, $MAX, $D]), $x('vc', [1, $Hk, $MAX, $D]), $x('pos', [1], DType::Int64), $H, $Hk);
        $g = new Graph(['o' => $akv->y, 'kc' => $akv->kCache, 'vc' => $akv->vCache]);
        // the previous formulation: where / one-hot cache writes, attention over the whole cache with a position mask
        $q4 = new Permute(new Reshape($in['q'], [1, $T, $H, $D]), [0, 2, 1, 3]);
        $k4 = new Permute(new Reshape($in['k'], [1, $T, $Hk, $D]), [0, 2, 1, 3]);
        $v4 = new Permute(new Reshape($in['v'], [1, $T, $Hk, $D]), [0, 2, 1, 3]);
        $positions = new Iota(1, 0, $T) + $pos;
        $kc = $T === 1 ? new CacheSet($in['kc'], $k4, I([$pos])) : new CacheSetChunk($in['kc'], $k4, $positions);
        $vc = $T === 1 ? new CacheSet($in['vc'], $v4, I([$pos])) : new CacheSetChunk($in['vc'], $v4, $positions);
        $mask = new Less(new Reshape($positions, [$T, 1]), new Iota(2, 1, $MAX));   // masked: the keys after each token
        $want = flat(new Reshape(new Permute(new Attention($q4, $kc, $vc, $mask), [0, 2, 1, 3]), [1, $T, $H * $D]));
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
    $cc = new CausalConv1d($x3, $s0, $w, true); [$y3, $n3] = [$cc->y, $cc->state];
    $st = $s0; $ys = [];
    for ($t = 0; $t < 3; $t++) { $step = new CausalConv1d(new Slice($x3, [[null, null], [$t, $t + 1]]), $st, $w, true); [$yt, $st] = [$step->y, $step->state]; $ys = array_merge($ys, flat($yt)); $st = P()->compute($st); }
    close(flat($y3), $ys, 1e-6, 'T tokens y');
    close(flat($n3), flat($st), 0.0, 'T tokens state');
});

t('add_rms_norm: rms_norm(x + r) and x + r', function () {
    mt_srand(9);
    $vals = fn($n) => array_map(fn() => mt_rand(-2000, 2000) / 500, range(1, $n));
    foreach ([DType::Float32, DType::Float16] as $dt) {
        $in = ['x' => P()->compute(new Cast(F($vals(3 * 96), [1, 3, 96]), $dt)), 'r' => P()->compute(new Cast(F($vals(3 * 96), [1, 3, 96]), $dt))];
        $ar = new AddRmsNorm(new Input('x', $dt, [1, 3, 96]), new Input('r', $dt, [1, 3, 96]), F($vals(96), [96]), 1e-6, true);
        $g = new Graph(['y' => $ar->norm, 'sum' => $ar->sum]);
        $want = Skein\internal\reference()->compute($g, $in);
        close(flat(new Cast($want[1], DType::Float32)), flat(new Cast($in['x'] + $in['r'], DType::Float32)), 0.0, "{$dt->name} sum");
    }
});

t('while_loop, cond, custom_vjp, stop_gradient', function () {
    /* Collatz-like doubling until the sum passes 20: the number of iterations depends on the value; grad() through it (bounded) */
    $x = new Input('x', DType::Float32, [2]);
    $r = new WhileLoop(fn($c) => new Less(new Sum($c['v']), 20.0), fn($c) => ['v' => $c['v'] * 2.0, 'n' => $c['n'] + 1],
        ['v' => $x, 'n' => new Cast(0, DType::Int64)], 16);
    $g = new Graph(['v' => $r->carries['v'], 'n' => $r->carries['n'], 'dx' => Skein\grad(new Sum($r->carries['v']), ['x' => $x])['x']]);
    [$v, $n, $dx] = P()->compute($g, ['x' => F([1.0, 2.0])]);
    close(flat($v), [8, 16]);
    check(flat($n) === [3], 'three iterations');
    close(flat($dx), [8, 8]);
    $u = new WhileLoop(fn($c) => new Less(new Sum($c['v']), 20.0), fn($c) => ['v' => $c['v'] * 2.0], ['v' => $x]);   /* unbounded: no gradient */
    try { Skein\grad(new Sum($u->carries['v']), ['x' => $x]); check(false, 'grad() of an unbounded loop'); } catch (Error $e) { check(str_contains($e->getMessage(), 'max_trips'), $e->getMessage()); }

    /* cond: one Expression or keyed arrays; the operands named or read from outside */
    $p = new Input('p', DType::Float32, []);
    $one = new Cond(new Less($p, 0.0), fn($o) => $o['a'] * -1.0, fn($o) => new Sqrt($o['a']), ['a' => $p]);
    $two = new Cond(new Less($p, 0.0), fn() => ['s' => $p * 2.0, 'k' => new Cast(1, DType::Int64)], fn() => ['s' => $p * 3.0, 'k' => new Cast(2, DType::Int64)]);
    $cg = new Graph(['one' => $one, 's' => $two->results['s'], 'k' => $two->results['k'], 'd' => Skein\grad($one, ['p' => $p])['p']]);
    [$o1, $s, $k, $d] = P()->compute($cg, ['p' => F([4.0], [])]);
    close(flat($o1), [2]); close(flat($s), [12]); check(flat($k) === [2], 'false branch'); close(flat($d), [0.25]);
    [$o1, $s, $k, $d] = P()->compute($cg, ['p' => F([-4.0], [])]);
    close(flat($o1), [4]); close(flat($s), [-8]); check(flat($k) === [1], 'true branch'); close(flat($d), [-1]);

    /* custom_vjp: the given gradient (clipped), not the function's; stop_gradient: none */
    $y = new Input('y', DType::Float32, [3]);
    $f = new CustomVjp(fn($a) => $a['y'] * $a['y'], fn($a, $out, $ct) => ['y' => new Minimum(new Maximum($ct * $a['y'] * 2.0, -1.0), 1.0)], ['y' => $y]);
    $h = new StopGradient($y * 5.0) * $y;
    $vg = new Graph(['f' => $f, 'df' => Skein\grad(new Sum($f), ['y' => $y])['y'], 'dh' => Skein\grad(new Sum($h), ['y' => $y])['y']]);
    [$fv, $df, $dh] = P()->compute($vg, ['y' => F([0.25, 3.0, -2.0])]);
    close(flat($fv), [0.0625, 9, 4]);
    close(flat($df), [0.5, 1, -1]);
    close(flat($dh), [1.25, 15, -10]);

    /* regression (round 39): a gradient function that calls the function it differentiates recursed until the process was OOM-killed
     * (12 GB); now an error at a depth no real nesting reaches */
    $self = function ($v) use (&$self) { return new CustomVjp(fn($a) => $a['v'] * 2.0, fn($a, $out, $ct) => ['v' => $self($ct)], ['v' => $v]); };
    try { $self($y); check(false, 'a self-recursive custom_vjp'); } catch (LogicException $e) { check(str_contains($e->getMessage(), 'nested 32 deep'), $e->getMessage()); }
});

t('round 46 API names: one name per concept (flip axis:, nll_loss targets:, linear/conv weight: bias:, transformer_block dropout:, warmupCosine lr:)', function () {
    $x = F([1, 2, 3, 4, 5, 6], [2, 3]);
    close(flat(new Flip($x, axis: 1)), [3, 2, 1, 6, 5, 4]);
    $logp = F([-1, -2, -3, -4], [2, 2]);
    close(flat(new NllLoss($logp, target: new Cast(F([1, 0]), DType::Int64), reduction: 'none')), [2, 3]);
    close(flat(new Affine($x, weight: F([1, 0, 0, 0, 1, 0], [2, 3]), bias: F([10, 20]))), [11, 22, 14, 25]);
    close(flat(new Conv1d(F([1, 2, 3], [1, 1, 3]), weight: F([1, 1], [1, 1, 2]), bias: F([1]))), [4, 6]);
    close(flat(new Conv2d(F([1, 2, 3, 4], [1, 1, 2, 2]), weight: F([1], [1, 1, 1, 1]), bias: F([0]))), [1, 2, 3, 4]);
    check((new ReflectionMethod(Skein\nn\functional\TransformerBlock::class, '__construct'))->getParameters()[5]->name === 'dropout', 'TransformerBlock(dropout:)');
    close([Skein\train\Schedule::warmupCosine(lr: 2.0, warmup: 2, steps: 4)->lr(2)], [2]);
});

t('round 47 API names (Frode, on round 46): losses (input:, target:), schedules (steps:, minLr:), Loader(seqLen:), values first in save(); the helpers in internal namespaces', function () {
    $p = F([0.5, 1.5]); $q = F([1.0, 1.0]);
    close(flat(new MseLoss(input: $p, target: $q)), [0.25]);
    close(flat(new L1Loss(input: $p, target: $q, reduction: 'sum')), [1.0]);
    close(flat(new CrossEntropy(input: F([0, 0], [1, 2]), target: new Cast(F([1]), DType::Int64))), [log(2)]);
    close(flat(new NllLoss(input: F([-1, -2], [1, 2]), target: new Cast(F([1]), DType::Int64))), [2]);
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
    close(flat(new TakeAlongAxis($a, I([2, 0, -1, 1], [2, 2]), 1)), [3, 1, 6, 5]);
    // out of range: an index of another row was picked (a silent wrong answer); now an index take() refuses
    foreach ([[3, 0, 0, 0], [0, -4, 0, 0]] as $ix) {
        try { flat(new TakeAlongAxis($a, I($ix, [2, 2]), 1)); check(false, 'take_along_axis() out of range: no error for ' . json_encode($ix)); }
        catch (RuntimeException $e) { if (str_starts_with($e->getMessage(), 'take_along_axis() out of range: no error')) throw $e; }
        catch (Throwable) {}
    }
    // abs() of UInt8: max(x, -x) of a wrapped -x was not |x|
    $u = Buffers\Buffer::fromString(pack('C*', 8, 200, 0))->view(DType::UInt8, [3]);
    close(flat(new Abs($u)), [8, 200, 0]);
    close(flat(new Floor(F([INF, -INF, -1.5, 2.5]))), [INF, -INF, -2, 2]);
    $n = F([1, NAN, 3, NAN, -2], [5]);
    close(flat(new Argmax($n)), [1]);   // the first NaN (NumPy's, torch's)
    close(flat(new Argmin($n)), [1]);
    close(flat(new Argmax(F([1, 3, 3, -2]))), [1]);
});

t('all() and any() of more than 2^24 elements run on ggml alone (round 73: their Int32 counts could not be proven within 2^24 there, so a Float16 training step, which asks whether 28M gradients are all finite, had no target)', function () {
    if (!isset(Skein\backends()['ggml'])) return;
    $n = (1 << 24) + 8;   /* (made in the graph: 2^24 floats in PHP are past the test's memory limit) */
    $x = new Skein\Concat([new Skein\BroadcastTo(new Input('a', DType::Float32, [1]), [$n - 1]), new Input('b', DType::Float32, [1])], 0);
    $g = new Graph(['all' => new Cast(new Skein\All(new Skein\IsFinite($x)), DType::Float32), 'any' => new Cast(new Skein\Any(new Skein\Less($x, 0.0)), DType::Float32)]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    $r = array_map(fn($t) => $t->to(Buffers\CpuDevice::get()), $p->compute($g, ['a' => F([1.0], [1]), 'b' => F([1.0], [1])]));
    check(flat($r[0]) == [1.0] && flat($r[1]) == [0.0], 'all of 2^24 + 8 ones: true, any negative: false; got ' . json_encode([flat($r[0]), flat($r[1])]));
    $r = array_map(fn($t) => $t->to(Buffers\CpuDevice::get()), $p->compute($g, ['a' => F([1.0], [1]), 'b' => F([-INF], [1])]));
    check(flat($r[0]) == [0.0] && flat($r[1]) == [1.0], 'one -inf among them: all false, any true; got ' . json_encode([flat($r[0]), flat($r[1])]));
    check(flat(new Skein\All(F([], [0]))) == [true] && flat(new Skein\Any(F([], [0]))) == [false], 'empty reductions: all true, any false');
});

t('irfft of re and im of different shapes takes their broadcast shape, whatever frequencies it reads (round 74: n 1 reads no imaginary part, and an im broadcast to 2^41 elements gave an re-shaped result where torch.complex(re, im) fails)', function () {
    $re = F([1.0, 2.0], [2, 1]);
    $im = F([5.0, 6.0, 7.0], [3, 1, 1]);
    $y = new Skein\fft\Irfft($re, $im, 1);
    check($y->shape->toArray() === [3, 2, 1], 'the shape: ' . json_encode($y->shape->toArray()));
    close(flat($y), [1, 2, 1, 2, 1, 2]);
    $huge = new Skein\fft\Irfft($re, new Skein\BroadcastTo($im, [1 << 20, 1 << 21, 3, 1, 1]), 1);
    $threw = false;
    try { P()->compute($huge); } catch (Throwable $e) { $threw = true; }
    check($threw, 'an im broadcast to 2^41 times its size: an error');
});
