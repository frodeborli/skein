--TEST--
ggml: (archs round 6) a decode step's rows are padded up to the next power of two: eight callers that finish at different times (a step of 1 to 8 rows) run as the compositions of 2, 4 and 8 rows, not one for each count (a node compiles each in 650 ms: a Generator's measured round spent 2.6 of 5.4 s compiling the 6, 4, 3 and 2-row steps); the padding is copies of a row, its results dropped, and every caller's results equal the unbatched ones
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
use function Skein\setup_async;

$n = 32;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 32, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $m))]);
$row = fn(int $k) => Buffer::fromString(pack('f*', ...array_fill(0, $n, cos($k))))->view(DType::Float32, [1, $n]);
$steps = fn(int $k) => 4 + 3 * $k;   /* (caller k stops after this many steps) */
setup_async(fn($s) => Fiber::suspend($s));
$p = new Project(backend: 'ggml', maxBatch: 8, options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]);   // (every run asynchronous: callers overlap and are batched on any machine. On the Mac's fast CPU a pass of this graph ran under the 0.2 ms below which a run is synchronous, so the callers never overlapped: passes of 1 row, nothing to pad)
$fibers = $streams = $got = [];
for ($k = 0; $k < 8; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k, $steps, &$got) { for ($s = 0; $s < $steps($k); $s++) { $got[$k][] = $p->compute($g, ['x' => $row($k * 100 + $s)])[0]->toArray()[0]; usleep(300); } });
foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
$b = $p->stats($g)['batching'];
echo 'compositions: ', $b['compositions'] <= 3 ? 'at most 3 (2, 4, 8 rows)' : $b['compositions'], "\n";
echo 'padding used: ', $b['padded_rows'] > 0 ? 'yes' : 'no', "\n";
$ref = new Project(backend: 'reference');
$bad = 0;
for ($k = 0; $k < 8; $k++) for ($s = 0; $s < $steps($k); $s++) {
    $want = $ref->compute($g, ['x' => $row($k * 100 + $s)])[0]->toArray()[0];
    foreach ($want as $i => $v) if (abs($v - $got[$k][$s][$i]) > 1e-6) $bad++;
}
echo 'results equal the unbatched ones: ', $bad ? "no ($bad)" : 'yes', "\n";
?>
--EXPECT--
compositions: at most 3 (2, 4, 8 rows)
padding used: yes
results equal the unbatched ones: yes
