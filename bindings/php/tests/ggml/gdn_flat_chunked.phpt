--TEST--
(compiler 4) gated_delta_rule over a flat token batch, decomposed in chunks of 64 tokens (FLA's chunked form, the states carried from chunk to chunk): the reference backend and ggml-cpu against a Float64 recurrence token by token at N = 24, 200 and 2048, and its steps a fixed number a chunk (it was one block over all N, inverted by squarings of an N x N matrix: on a GPU's products garbage from about 24 tokens)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\{Buffer, DType}; use Skein\{GatedDeltaRule, Graph, Input};
[$Hk, $Hv, $d, $S] = [1, 2, 16, 4];
$f32 = fn(array $v, array $s) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$rnd = function (int $n, int $seed, callable $f) { mt_srand($seed); $o = []; for ($i = 0; $i < $n; $i++) $o[] = $f(mt_rand(0, 1 << 30) / (1 << 30)); return $o; };
// four sequences (Hv = 2 value heads over Hk = 1 key head, d = 16): 45% of the tokens, none, the rest less one, one; their states not zero.
// Decays from -0.002 (a long memory) to -1.5, beta from 0.05 to 0.95.
// The tolerance, 2e-5 relative (|x - y| <= 2e-5 (1 + |y|)): the rule is computed in Float32 (2^-24 = 6e-8 a rounding); with q and k of unit
// length and beta in (0, 1), each token's update S exp(g) (I - beta k k^T) is non-expansive, so earlier roundings do not grow, and a chunk sums at
// most 64 tokens' terms: a few hundred roundings at most, about 1e-5 (measured: 1e-7 .. 5e-7). The old form's error on a GPU was 1e2.
$ops = [];
foreach ([24, 200, 2048] as $N) {
    $a = intdiv($N * 45, 100); $lens = [$a, 0, $N - $a - 1, 1];
    $starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
    $q = $rnd($N * $Hk * $d, 1, fn($u) => 2 * $u - 1); $k = $rnd($N * $Hk * $d, 2, fn($u) => 2 * $u - 1); $v = $rnd($N * $Hv * $d, 3, fn($u) => 2 * $u - 1);
    $g = $rnd($N * $Hv, 4, fn($u) => -0.002 - 1.5 * $u * $u); $be = $rnd($N * $Hv, 5, fn($u) => 0.05 + 0.9 * $u); $s0 = $rnd($S * $Hv * $d * $d, 6, fn($u) => 0.5 * (2 * $u - 1));
    // the Float64 recurrence, token by token in each sequence: S = S exp(g); S += k (x) ((v - S^T k) beta); o = S^T q (q, k l2-normalised, q / sqrt(d))
    $st = $s0; $o = array_fill(0, $N * $Hv * $d, 0.0);
    $nrm = function (array $x) { $s = sqrt(array_sum(array_map(fn($y) => $y * $y, $x)) + 1e-6); return array_map(fn($y) => $y / $s, $x); };
    foreach ($lens as $r => $len) for ($t = $starts[$r]; $t < $starts[$r] + $len; $t++) for ($h = 0; $h < $Hv; $h++) {
        $kh = intdiv($h, intdiv($Hv, $Hk));
        $kk = $nrm(array_slice($k, ($t * $Hk + $kh) * $d, $d)); $qq = array_map(fn($y) => $y / sqrt($d), $nrm(array_slice($q, ($t * $Hk + $kh) * $d, $d)));
        $base = ($r * $Hv + $h) * $d * $d; $e = exp($g[$t * $Hv + $h]); $b = $be[$t * $Hv + $h];
        for ($i = 0; $i < $d * $d; $i++) $st[$base + $i] *= $e;
        for ($j = 0; $j < $d; $j++) { $mem = 0.0; for ($i = 0; $i < $d; $i++) $mem += $st[$base + $i * $d + $j] * $kk[$i];
            $dl = ($v[($t * $Hv + $h) * $d + $j] - $mem) * $b; for ($i = 0; $i < $d; $i++) $st[$base + $i * $d + $j] += $kk[$i] * $dl; }
        for ($j = 0; $j < $d; $j++) { $acc = 0.0; for ($i = 0; $i < $d; $i++) $acc += $st[$base + $i * $d + $j] * $qq[$i]; $o[($t * $Hv + $h) * $d + $j] = $acc; }
    }
    $in = fn($n, $s, $dt = DType::Float32) => new Input($n, $dt, $s);
    [$ro, $rs] = array_values((new GatedDeltaRule($in('q', [1, $N, $Hk, $d]), $in('k', [1, $N, $Hk, $d]), $in('v', [1, $N, $Hv, $d]), $in('g', [1, $N, $Hv]), $in('b', [1, $N, $Hv]), $in('s', [$S, $Hv, $d, $d]), starts: $in('st', [$S + 1], DType::Int64)))->results);
    $gr = new Graph(['o' => $ro, 's' => $rs]);
    $x = ['q' => $f32($q, [1, $N, $Hk, $d]), 'k' => $f32($k, [1, $N, $Hk, $d]), 'v' => $f32($v, [1, $N, $Hv, $d]), 'g' => $f32($g, [1, $N, $Hv]), 'b' => $f32($be, [1, $N, $Hv]), 's' => $f32($s0, [$S, $Hv, $d, $d]), 'st' => slots_i($starts)];
    foreach (['reference' => new Skein\Project(backend: 'reference'), 'ggml-cpu' => new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0'])] as $lb => $p) {
        $r = array_map('slots_flat', $p->compute($gr, $x));
        $err = 0.0; foreach ([[$r[0], $o], [$r[1], $st]] as [$got, $want]) foreach ($want as $i => $w) $err = max($err, abs($got[$i] - $w) / (1 + abs($w)));
        printf("N=%d %s: %s\n", $N, $lb, $err <= 2e-5 ? 'within 2e-5 of the Float64 recurrence' : sprintf('OFF by %.2e', $err));
        if ($lb === 'ggml-cpu') $ops[$N] = $p->stats($gr)['plans'][0]['operations'];
    }
}
// the steps: 1, 4 and 32 chunks; each chunk a fixed number more (about 38: the chunk's products with the states and its new states), so the
// work grows as the tokens do (the old form: a few steps, but N x N products, N^3 log N)
$per = [($ops[200] - $ops[24]) / 3, ($ops[2048] - $ops[200]) / 28];
echo 'steps a chunk: ', $per[0] >= 30 && $per[0] <= 45 && $per[1] >= 30 && $per[1] <= 45 ? 'from 30 to 45, the same from 4 to 32 chunks' : 'NOT a fixed number: ' . json_encode($ops), "\n";
?>
--EXPECT--
N=24 reference: within 2e-5 of the Float64 recurrence
N=24 ggml-cpu: within 2e-5 of the Float64 recurrence
N=200 reference: within 2e-5 of the Float64 recurrence
N=200 ggml-cpu: within 2e-5 of the Float64 recurrence
N=2048 reference: within 2e-5 of the Float64 recurrence
N=2048 ggml-cpu: within 2e-5 of the Float64 recurrence
steps a chunk: from 30 to 45, the same from 4 to 32 chunks
