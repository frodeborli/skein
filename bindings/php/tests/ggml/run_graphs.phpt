--TEST--
ggml-cuda, SKEIN_GGML_RUN_GRAPHS=1 (round 88): a run as one CUDA graph, replayed. The inputs change between replays and the results change with them (host inputs uploaded before the replay; device inputs at another address captured anew); a symbolic dimension's sizes in turn, each right; the plan's backend_info counts captures and replays
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--ENV--
SKEIN_GGML_RUN_GRAPHS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh, Add};

$n = 64;
$m = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$x = new Input('x', DType::Float32, [null, $n]);
$y = new Tanh(new Add(new MatMul(new Tanh(new Add(new MatMul($x, $m), 0.25)), $m), -0.1));
$g = new Graph(['y' => $y]);
$cuda = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$ref = new Project(backend: 'reference');
$host = fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize();
$rows = function (int $r, int $seed) use ($n) { $v = []; for ($i = 0; $i < $r * $n; $i++) $v[] = sin(($i + 1) * 0.013 * $seed); return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, [$r, $n]); };
$bad = []; $prev = null; $changed = 0;
foreach ([[2, 1], [2, 2], [2, 3], [2, 4], [2, 5], [3, 6], [2, 7], [3, 8], [2, 9]] as $k => [$r, $seed]) {   // (rows 2 replayed with new values; 3 a plan of its own, in turn)
    $in = $rows($r, $seed);
    if ($k === 4) $in = $in->to(new Skein\ggml\Device('ggml-cuda:0'));   // (a device input: its memory is not the plan's)
    [$got] = $cuda->compute($g, ['x' => $in]);
    [$want] = $ref->compute($g, ['x' => $rows($r, $seed)]);
    $got = $host($got); $want = $want->jsonSerialize();
    $err = 0.0;
    foreach ($want as $a => $row) foreach ($row as $b => $v) $err = max($err, abs($v - $got[$a][$b]));
    if ($err > 2e-3) $bad[] = "run $k ($r rows): off by $err";
    if ($prev !== null && $got !== $prev) $changed++;
    $prev = $got;
}
$info = [];
foreach ($cuda->stats($g)['plans'] as $pl) $info[] = $pl['backend_info'] ?? [];
$caps = array_sum(array_column($info, 'run_graph_captures')); $reps = array_sum(array_column($info, 'run_graph_replays'));
echo $bad ? implode("\n", $bad) : 'right at every run', "\n";
echo "results changed $changed of 8 times; ", $caps > 0 && $reps > 0 ? 'captured and replayed' : "captures $caps, replays $reps", "\n";
?>
--EXPECT--
right at every run
results changed 8 of 8 times; captured and replayed
