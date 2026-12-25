--TEST--
ggml: (round 103) a stage measured only at one row, whose pass has a large fixed cost (100 ms: the plugin's test hook pass_delay_us; b about 0), gathers the rows close behind it: 16 callers at once through a fast first stage, and the slow stage runs them in passes of 8 rows or more (8 is the first rows-a-pass limit), at most 2 passes. Before, the time of a pass past the largest size measured was extrapolated in proportion (15 rows: 1.5 s), so the stage never waited and ran the first row alone (Qwen3.8-27B over a 3090 and a ggml-rpc device: 3.7 rows a pass)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || count(Skein\backends()['ggml'] ?? []) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, MatMul, Sigmoid, Tanh};
use function Skein\setup_async;

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

$devs = Skein\backends()['ggml'];
$cpu = in_array('ggml-cpu:0', $devs) ? 'ggml-cpu:0' : end($devs);
$d0 = array_values(array_filter($devs, fn($d) => $d !== $cpu))[0]; $d1 = $cpu;
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
for ($i = 0; $i < 3; $i++) $a = new Sigmoid(new Add(new MatMul($a, $m), 0.02));
$g = new Graph(['y' => $a]);
$plain = new Project(backend: 'ggml', options: ['device' => $cpu]);
$two = new Project(backend: 'auto', options: ['async_min_ns' => 0, 'devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1"],
    'stage_options' => ['ggml' => ['pass_delay_us' => "$d0=5000;$d1=100000", 'threads' => 1]]]);   /* (threads: ggml-cpu's computing in one thread, a
    * few microseconds a row, so that the pass's cost is the hook's whatever the machine's load: with its 28 threads and every core busy (a gate's
    * load), its barriers made a pass of 8 rows 470 ms against 204 ms for one, a measured 37 ms a row, and the rule rightly ran 5 rows without the
    * 3 due next: {"3":1,"5":1,"8":1}, twice in 10 runs) */
$host = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
for ($i = 0; $i < 3; $i++) $two->compute($g, ['x' => $row($i)]);   /* (one-row passes only: the slow stage measured at 1 row) */
$before = $two->stats($g)['pipeline']['stages'][1]['batch_rows'];

setup_async(fn($s) => Fiber::suspend($s));
$fibers = $streams = $got = [];
for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(fn() => $host($two->compute($g, ['x' => $row(50 + $k)])[0])[0]);
foreach ($fibers as $k => $f) $streams[$k] = $f->start();
while ($fibers) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) {
        $s = $fibers[$k]->resume();
        if ($fibers[$k]->isTerminated()) { $got[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
    }
}
$d = 0;
foreach ($got as $k => $v) foreach ($host($plain->compute($g, ['x' => $row(50 + $k)])[0])[0] as $j => $w) $d = max($d, abs($v[$j] - $w));
echo "results: ", $d < 2e-3 ? 'as on one device' : "differ by $d", "\n";
$passes = [];
foreach ($two->stats($g)['pipeline']['stages'][1]['batch_rows'] as $rows => $c) if (($c -= $before[$rows] ?? 0) > 0) $passes[$rows] = $c;
echo "the slow stage's passes: ", array_sum($passes) <= 2 && min(array_keys($passes)) >= 8 ? '8 rows or more, at most 2' : json_encode($passes), "\n";
?>
--EXPECT--
results: as on one device
the slow stage's passes: 8 rows or more, at most 2
