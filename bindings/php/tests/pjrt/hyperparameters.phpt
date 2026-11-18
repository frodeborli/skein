--TEST--
pjrt: AdamW's hyperparameters and step are inputs (values of the run): new values every run use the one compiled plan (the plan cache and XLA's executable), and give what the reference backend gives
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\Adamw;
$f32 = fn(array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [count($v)]);
$s = fn(float $x, DType $dt) => Buffer::fromString(pack($dt === DType::Float64 ? 'e' : 'g', $x))->view($dt, []);
$p = new Input('p', DType::Float32, [4]); $gr = new Input('g', DType::Float32, [4]); $m = new Input('m', DType::Float32, [4]); $v = new Input('v', DType::Float32, [4]);
$h = []; foreach (['t' => DType::Float32, 'lr' => DType::Float64, 'b1' => DType::Float64, 'b2' => DType::Float64, 'eps' => DType::Float64, 'wd' => DType::Float64] as $k => $dt) $h[$k] = new Input($k, $dt, []);
[$p2, $m2, $v2] = array_values((new Adamw($p, $gr, $m, $v, $h['t'], $h['lr'], $h['b1'], $h['b2'], $h['eps'], $h['wd']))->results);
$graph = new Graph(['p' => $p2, 'm' => $m2, 'v' => $v2]);
$pp = new Skein\Project(backend: 'pjrt'); $pref = new Skein\Project(backend: 'reference');
$base = ['p' => $f32([1, 2, 3, 4]), 'g' => $f32([0.5, -1, 0.25, 2]), 'm' => $f32([0.1, 0.1, 0, -0.2]), 'v' => $f32([0.01, 0.02, 0.03, 0.04])];
$worst = 0.0;
foreach ([[1, 1e-3, 0.9, 0.999, 1e-8, 1e-2], [2, 3e-4, 0.8, 0.99, 1e-6, 0.0], [7, 1e-1, 0.95, 0.9999, 1e-8, 0.1]] as [$t, $lr, $b1, $b2, $eps, $wd]) {
    $in = $base + ['t' => $s($t, DType::Float32), 'lr' => $s($lr, DType::Float64), 'b1' => $s($b1, DType::Float64), 'b2' => $s($b2, DType::Float64), 'eps' => $s($eps, DType::Float64), 'wd' => $s($wd, DType::Float64)];
    $a = $pp->compute($graph, $in); $b = $pref->compute($graph, $in);
    foreach ([0, 1, 2] as $k) foreach (array_map(null, $a[$k]->to(Buffers\CpuDevice::get())->toArray(), $b[$k]->toArray()) as [$x, $y]) $worst = max($worst, abs($x - $y) / (1e-6 + abs($y)));
}
$pl = $pp->stats($graph)['plans'];
printf("%d plan, %d runs, %d plan cache hits; %s; the same as the reference: %s\n", count($pl), $pl[0]['runs'], $pl[0]['plan_cache_hits'], $pl[0]['backend_info']['executable'] === 'compiled' || $pl[0]['backend_info']['executable'] === 'disk cache' ? 'one executable' : '?', $worst < 1e-5 ? 'yes' : "no ($worst)");
?>
--EXPECT--
1 plan, 3 runs, 0 plan cache hits; one executable; the same as the reference: yes
