--TEST--
ggml: (ternary round 9) prepared calls (Project::prepare(), Skein\Call::run()) of fibers coalesce into batched passes as computeInto()'s do: three callers, each with its call of a slot pool's step (state = state * 0.5 + x, read and written back in place), the row and slot written into the call's own tensors between runs, five steps; the pool equals the reference's and the calls shared passes. A call that queues for a batched pass leaves the destinations to that pass (libskein: their placing skipped for it), the results are the same
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, SetRows, Take};
use function Skein\setup_async;

$S = 5; $W = 3;
$pool = new Input('p', DType::Float32, [$S, $W]);
$s = new Input('s', DType::Int64, ['batch']); $x = new Input('x', DType::Float32, ['batch', $W]);
$g = new Graph(['y' => new SetRows($pool, $s, new Take($pool, $s, 0) * 0.5 + $x)]);
$t = fn(array $v, array $sh) => Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $sh);
$init = array_map(fn($i) => ($i % 7) / 7, range(0, $S * $W - 1));
$rowOf = fn(int $k, int $step) => [$k + $step * 0.25, $k - $step * 0.5, 1.0 + $k * $step];
setup_async(fn($f) => Fiber::suspend($f));
$p = new Project(backend: 'ggml', maxBatch: 4, options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]);   // (every run asynchronous: the callers overlap on any machine)
$dst = $t($init, [$S, $W]);
$fibers = $streams = [];
for ($k = 0; $k < 3; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $dst, $t, $rowOf, $k) {
    $xT = $t([0, 0, 0], [1, 3]);
    $sT = Buffer::fromString(pack('q', 0))->view(DType::Int64, [1]);
    $call = $p->prepare($g, ['y' => $dst], ['p' => $dst, 's' => $sT, 'x' => $xT]);
    for ($step = 0; $step < 5; $step++) {
        $sT[0] = $k + 1;   /* (callers hold slots 1, 2, 3; 0 and 4 are no one's) */
        foreach ($rowOf($k, $step) as $c => $v) $xT[0][$c] = $v;
        $call->run();
        usleep(300);
    }
});
foreach ($fibers as $k => $f) { $st = $f->start(); if (!$f->isTerminated()) $streams[$k] = $st; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $st = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $st; }
}
\Skein\reset_async();
$b = $p->stats($g)['batching'];
echo 'calls shared passes: ', $b['coalesced_runs'] > 0 && $b['passes'] < 15 ? 'yes' : json_encode($b), "\n";
$want = $init;
for ($k = 0; $k < 3; $k++) for ($step = 0; $step < 5; $step++) {
    $r = $rowOf($k, $step);
    for ($c = 0; $c < $W; $c++) $want[($k + 1) * $W + $c] = $want[($k + 1) * $W + $c] * 0.5 + $r[$c];
}
$got = array_merge(...$dst->to(Buffers\CpuDevice::get())->toArray());
$bad = 0; foreach ($want as $i => $v) if (abs($v - $got[$i]) > 1e-5) $bad++;
echo 'the pool equals the reference: ', $bad ? "no ($bad)" : 'yes', "\n";
?>
--EXPECT--
calls shared passes: yes
the pool equals the reference: yes
