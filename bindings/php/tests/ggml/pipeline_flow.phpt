--TEST--
ggml: (round 103) a pipeline is not a barrier: two stages of different speeds (the second about 15 times slower: the plugin's test hook pass_delay_us), 12 callers that come 2 ms apart and make 8 one-row calls each (decode). The first stage runs what has come to it as soon as its device is free, without waiting for the calls still in the slow stage; the slow stage runs bigger passes of what has piled up in front of it; every result equals the one device's. stats() and explain() show each stage's time shares and passes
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
$others = array_values(array_filter($devs, fn($d) => $d !== $cpu));
$d0 = $others[0]; $d1 = $cpu;
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
for ($i = 0; $i < 3; $i++) $a = new Sigmoid(new Add(new MatMul($a, $m), 0.02));
$g = new Graph(['y' => $a]);
$plain = new Project(backend: 'ggml', options: ['device' => $cpu]);
$two = new Project(backend: 'auto', options: ['async_min_ns' => 0, 'devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1"],
    'stage_options' => ['ggml' => ['pass_delay_us' => "$d0=1000;$d1=15000"]]]);
$host = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
$two->compute($g, ['x' => $row(0)]);   /* (the stages made and measured once) */

setup_async(fn($s) => Fiber::suspend($s));
$C = 12; $steps = 8; $gap = 2e6;
/* (round 104) the part runs twice, the second measured: the first compiles the plans of the row counts it meets (a pass at a new row count
 * compiles first: ggml-cuda 4 to 10 ms for 8 to 10 rows against 1.2 for one), and with them the first stage's busy time was a third of the
 * run's, the slow stage's twice that or a little less: 6 runs in 40 failed the busy check below) */
$part = function () use ($two, $g, $host, $row, $C, $steps, $gap) {
$fibers = $streams = $got = [];
$t0 = hrtime(true); $next = 0;
while ($next < $C || $fibers) {
    while ($next < $C && hrtime(true) - $t0 >= $next * $gap) {
        $k = $next++;
        $fibers[$k] = new Fiber(function () use ($two, $g, $host, $row, $k, $steps) { $out = []; for ($r = 0; $r < $steps; $r++) $out[] = $host($two->compute($g, ['x' => $row($k * 100 + $r)])[0])[0]; return $out; });
        $streams[$k] = $fibers[$k]->start();
    }
    if (!$fibers) { usleep(200); continue; }
    $r = $streams; $w = $e = null;
    $wait = $next < $C ? max(0, $t0 + $next * $gap - hrtime(true)) : 10e9;
    if (!stream_select($r, $w, $e, 0, (int)min(10e6, $wait / 1000))) continue;
    foreach ($r as $k => $_) {
        $s = $fibers[$k]->resume();
        if ($fibers[$k]->isTerminated()) { $got[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
    }
}
return $got;
};
$part();
usleep(100000);
$before = $two->stats($g)['pipeline']['stages'];
$got = $part();
$after = $two->stats($g)['pipeline']['stages'];
$d = 0;
foreach ($got as $k => $rs) foreach ($rs as $r => $v) foreach ($host($plain->compute($g, ['x' => $row($k * 100 + $r)])[0])[0] as $j => $w) $d = max($d, abs($v[$j] - $w));
echo "results: ", $d < 2e-3 ? 'as on one device' : "differ by $d", "\n";
$mean = [];
foreach ($after as $i => $s) {   /* (the passes of this part: the histogram of rows a pass, after less before) */
    $p = $rw = 0;
    foreach ($s['batch_rows'] as $rows => $c) { $c -= $before[$i]['batch_rows'][$rows] ?? 0; $p += $c; $rw += $c * $rows; }
    $mean[$i] = $rw / max(1, $p);
    echo "stage $i: ", $rw, " rows\n";
}
echo "the slow stage runs bigger passes: ", $mean[1] >= 1.5 * $mean[0] ? 'yes' : sprintf('no (%.2f against %.2f rows a pass)', $mean[1], $mean[0]), "\n";
echo "the first stage is not held back for the calls in the slow stage: ", $after[0]['gather_share'] < 0.1 ? 'yes' : "no ({$after[0]['gather_share']} of its time)", "\n";
$busy = array_map(fn($i) => $after[$i]['busy_ms'] - $before[$i]['busy_ms'], [0, 1]);   /* (this part's) */
echo "the slow stage is the busy one: ", $busy[1] > 2 * $busy[0] ? 'yes' : sprintf('no (%.1f ms against %.1f)', $busy[1], $busy[0]), "\n";
$keys = ['busy_share', 'gather_share', 'idle_share', 'batch_rows', 'mean_rows', 'pass_ms', 'rows_a_pass', 'rows_a_pass_source', 'link_ms', 'link_share'];
echo "stats: ", count(array_diff($keys, array_keys($after[0]))) === 0 ? 'every key' : 'missing ' . implode(', ', array_diff($keys, array_keys($after[0]))), "\n";
echo "explain: ", substr_count($two->explain($g), "    stage ") === 2 ? 'each stage' : $two->explain($g), "\n";
?>
--EXPECT--
results: as on one device
stage 0: 96 rows
stage 1: 96 rows
the slow stage runs bigger passes: yes
the first stage is not held back for the calls in the slow stage: yes
the slow stage is the busy one: yes
stats: every key
explain: each stage
