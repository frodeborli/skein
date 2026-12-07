--TEST--
ggml: (archs round 6) rows padded to a power of two with copies of the first call leave the slot pool exactly as the unpadded passes do: three callers (padded to four rows) each read their slot of a pool, update it with the new row (state = state * 0.5 + x) and write it back with set_rows, five steps, in place; the pool equals the reference's, and the pass was padded. Operations that accumulate into a slot are never batched: scatter_add and scatter_max are refused by the batch analysis, so they are never padded
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, SetRows, Take, ScatterAdd, ScatterMax};
use function Skein\setup_async;

$S = 5; $W = 3;
$pool = new Input('p', DType::Float32, [$S, $W]);
$s = new Input('s', DType::Int64, ['batch']); $x = new Input('x', DType::Float32, ['batch', $W]);
$g = new Graph(['y' => new SetRows($pool, $s, new Take($pool, $s, 0) * 0.5 + $x)]);
$t = fn(array $v, array $sh) => Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $sh);
$init = array_map(fn($i) => ($i % 7) / 7, range(0, $S * $W - 1));
$row = fn(int $k, int $step) => $t([$k + $step * 0.25, $k - $step * 0.5, 1.0 + $k * $step], [1, $W]);
$slot = fn(int $k) => Buffer::fromString(pack('q', $k + 1))->view(DType::Int64, [1]);   /* (callers hold slots 1, 2, 3; 0 and 4 are no one's) */
setup_async(fn($f) => Fiber::suspend($f));
$p = new Project(backend: 'ggml', maxBatch: 4, options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]);   // (every run asynchronous: callers overlap and are batched on any machine. On the Mac's fast CPU a pass of this graph ran under the 0.2 ms below which a run is synchronous, so the callers never overlapped: passes of 1 row, nothing to pad)
$dst = $t($init, [$S, $W]);
$fibers = $streams = [];
for ($k = 0; $k < 3; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $dst, $row, $slot, $k) {
    for ($step = 0; $step < 5; $step++) { $p->computeInto($g, ['y' => $dst], ['p' => $dst, 's' => $slot($k), 'x' => $row($k, $step)]); usleep(300); }
});
foreach ($fibers as $k => $f) { $st = $f->start(); if (!$f->isTerminated()) $streams[$k] = $st; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $st = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $st; }
}
$b = $p->stats($g)['batching'];
echo 'padded: ', $b['padded_rows'] > 0 ? 'yes' : 'no', "\n";
/* the reference: each caller's slot updated five times */
$want = $init;
for ($k = 0; $k < 3; $k++) for ($step = 0; $step < 5; $step++) {
    $r = [$k + $step * 0.25, $k - $step * 0.5, 1.0 + $k * $step];
    for ($c = 0; $c < $W; $c++) $want[($k + 1) * $W + $c] = $want[($k + 1) * $W + $c] * 0.5 + $r[$c];
}
$got = array_merge(...$dst->to(Buffers\CpuDevice::get())->toArray());
$bad = 0; foreach ($want as $i => $v) if (abs($v - $got[$i]) > 1e-5) $bad++;
echo 'the pool equals the reference: ', $bad ? "no ($bad)" : 'yes', "\n";
foreach ([ScatterAdd::class, ScatterMax::class] as $cls) {
    $sa = new Graph(['y' => new $cls($pool, $s, $x, 0)]);
    echo basename(str_replace('\\', '/', $cls)), ' batched: ', Project::default()->stats($sa)['batching']['enabled'] ? 'yes' : 'no', "\n";
}
?>
--EXPECT--
padded: yes
the pool equals the reference: yes
ScatterAdd batched: no
ScatterMax batched: no
