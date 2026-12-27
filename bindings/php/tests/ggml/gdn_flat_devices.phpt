--TEST--
(compiler 4) gated_delta_rule over a flat token batch on every ggml device, where the plugin's slot kernels do not take it (ggml-vulkan, ggml-cpu, and ggml-cuda for a state that is not a slot pool: core's decomposition in chunks of 64), against the slot path (each sequence its own gated_delta_rule, ggml's kernel) on the same device, at 1000 tokens with inputs as a trained layer's: decays near 1, beta near 1, keys close to one another (the old decomposition, one N x N block inverted by Neumann squarings, gave states 10x too large on ggml-vulkan from about 24 tokens of such inputs)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\{Buffer, DType}; use Skein\{GatedDeltaRule, Graph, Input};
[$H, $d, $S, $N] = [2, 64, 4, 1000];
$a = intdiv($N * 60, 100); $lens = [$a, 0, $N - $a - 1, 1];   // a sequence over many chunks, none, the rest less one, one; their states not zero
$starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
$f32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $n, int $seed, callable $f) { mt_srand($seed); $o = []; for ($i = 0; $i < $n; $i++) $o[] = $f(mt_rand(0, 1 << 30) / (1 << 30), $i); return $o; };
$dir = $rnd($H * $d, 7, fn($u) => 2 * $u - 1);
$x = ['q' => slots_rand([1, $N, $H, $d], DType::Float32, 1), 'k' => $f32($rnd($N * $H * $d, 2, fn($u, $i) => $dir[$i % ($H * $d)] + 0.3 * (2 * $u - 1)), [1, $N, $H, $d]),
      'v' => slots_rand([1, $N, $H, $d], DType::Float32, 3), 'g' => $f32($rnd($N * $H, 4, fn($u) => -0.002 * $u), [1, $N, $H]), 'b' => $f32($rnd($N * $H, 5, fn($u) => 0.9 + 0.09 * $u), [1, $N, $H]),
      's' => slots_rand([$S, $H, $d, $d], DType::Float32, 6), 'st' => slots_i($starts)];
$in = fn($n, $s, $dt = DType::Float32) => new Input($n, $dt, $s);
[$fo, $fs] = array_values((new GatedDeltaRule($in('q', [1, $N, $H, $d]), $in('k', [1, $N, $H, $d]), $in('v', [1, $N, $H, $d]), $in('g', [1, $N, $H]), $in('b', [1, $N, $H]), $in('s', [$S, $H, $d, $d]), starts: $in('st', [$S + 1], DType::Int64)))->results);
$flat = new Graph(['o' => $fo, 's' => $fs]);
// the tolerance: relative (|x - y| <= 2e-5 (1 + |y|)), the two forms' Float32 roundings apart, on every device (the chunked form's products
// ask the highest precision). Measured on the 3090's box (12-27): ggml-cuda 2.2e-6, ggml-vulkan 2.4e-6, ggml-cpu 1.5e-6. The old one-block
// form with its Neumann squarings was 1.3e-4 (ggml-vulkan) and 8.9e-4 (ggml-cuda) at N = 1000 on easier inputs, and its state 32.9 for 2.76
// on a real layer's
$kinds = [];
$s0 = slots_flat($x['s']);
foreach (Skein\backends()['ggml'] as $dv) {
    $kind = preg_replace('/:\d+$/', '', $dv);
    $tol = 2e-5;
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $dv]);
    $f = array_map('slots_flat', $p->compute($flat, $x));
    $err = 0.0;
    foreach ($lens as $r => $len) {
        if ($len === 0) { foreach (array_slice($f[1], $r * $H * $d * $d, $H * $d * $d) as $i => $y) $err = max($err, abs($y - $s0[$r * $H * $d * $d + $i])); continue; }   // (its state as it was)
        [$po, $ps] = array_values((new GatedDeltaRule($in('q', [1, $len, $H, $d]), $in('k', [1, $len, $H, $d]), $in('v', [1, $len, $H, $d]), $in('g', [1, $len, $H]), $in('b', [1, $len, $H]), $in('s', [1, $H, $d, $d])))->results);
        $xs = ['s' => $x['s']->slice(0, $r, 1)];
        foreach (['q', 'k', 'v', 'g', 'b'] as $n) $xs[$n] = $x[$n]->slice(1, $starts[$r], $len);
        $w = array_map('slots_flat', $p->compute(new Graph(['o' => $po, 's' => $ps]), $xs));
        $oo = array_slice($f[0], $starts[$r] * $H * $d, $len * $H * $d); $so = array_slice($f[1], $r * $H * $d * $d, $H * $d * $d);
        foreach ([[$oo, $w[0]], [$so, $w[1]]] as [$got, $want]) foreach ($want as $i => $y) $err = max($err, abs($got[$i] - $y) / (1 + abs($y)));
    }
    if ($err > $tol) echo "$dv: OFF by ", sprintf('%.2e', $err), " (tolerance $tol)\n";
    $kinds[$kind] = true;
}
ksort($kinds);
echo 'flat equals the slot path on ', count($kinds), ' kinds of ggml device: ', implode(', ', array_keys($kinds)), "\n";
?>
--EXPECTF--
flat equals the slot path on %d kinds of ggml device: %s
