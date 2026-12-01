--TEST--
ggml: a pipeline of two stages and 4 callers that each make one-row calls in a loop (decode): every result equals the one device's, and the rows go through in passes of one or more rows. Until round 103 every round ran as one pass of 4 rows in each stage (a stage waited for every call on its way to it, a barrier); since, each stage runs what has come to it unless rows due within about a pass make a pass cheaper a token (the gather rule: pipeline_flow.phpt)
--SKIPIF--
<?php if (!extension_loaded('skein') || count(Skein\backends()['ggml'] ?? []) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use function Skein\setup_async;
use Skein\{Add, MatMul, Sigmoid, Tanh};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

$devs = Skein\backends()['ggml'];
$cpu = in_array('ggml-cpu:0', $devs) ? 'ggml-cpu:0' : end($devs);
$gpus = array_values(array_filter($devs, fn($d) => $d !== $cpu));
$d0 = $gpus[0] ?? $devs[0]; $d1 = $cpu;
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
for ($i = 0; $i < 3; $i++) $a = new Sigmoid(new Add(new MatMul($a, $m), 0.02));
$opts = ['async_min_ns' => 0];
$g = new Graph(['y' => $a]);
$plain = new Project(backend: 'ggml', options: $opts + ['device' => $cpu]);
$two = new Project(backend: 'auto', options: $opts + ['devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1"]]);
$host = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
foreach ([1, 2, 4] as $b) $two->compute($g, ['x' => F(array_fill(0, $b * $n, 0.5), [$b, $n])]);   /* (each composition compiles once) */

setup_async(fn($s) => Fiber::suspend($s));
$rounds = 12;
$fibers = $streams = $got = [];
for ($k = 0; $k < 4; $k++) {
    $fibers[$k] = new Fiber(function () use ($two, $g, $host, $row, $k, $rounds) { $out = []; for ($r = 0; $r < $rounds; $r++) $out[] = $host($two->compute($g, ['x' => $row($k * 100 + $r)])[0])[0]; return $out; });
}
$s0 = $two->stats($g)['pipeline']['stages'];
foreach ($fibers as $k => $f) $streams[$k] = $f->start();
while ($fibers) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
    foreach ($r as $k => $_) {
        $s = $fibers[$k]->resume();
        if ($fibers[$k]->isTerminated()) { $got[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
    }
}
$s1 = $two->stats($g)['pipeline']['stages'];
$d = 0;
foreach ($got as $k => $rs) foreach ($rs as $r => $v) foreach ($host($plain->compute($g, ['x' => $row($k * 100 + $r)])[0])[0] as $j => $w) $d = max($d, abs($v[$j] - $w));
echo "results: ", $d < 2e-3 ? 'same' : "differ by $d", "\n";
foreach ($s1 as $i => $s) {
    $p = $s['passes'] - $s0[$i]['passes']; $rw = $s['rows'] - $s0[$i]['rows'];
    echo "stage $i: $rw rows in ", $p >= 1 && $p <= $rw ? "one pass or more of one row or more" : "$p passes", "\n";
}
?>
--EXPECT--
results: same
stage 0: 48 rows in one pass or more of one row or more
stage 1: 48 rows in one pass or more of one row or more
