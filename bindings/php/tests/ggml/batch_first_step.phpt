--TEST--
ggml: (round 104) the first step of 64 callers at once runs them in a pass of 48 rows or more (max_batch 'auto'): the rows-a-pass cap goes straight to the rows waiting. It grew from 8 by doubling, one measured pass at a time, so a user's first run at 64 sequences ran passes of 8, then 16, then 32 (the 35B on a 3090: the first of three runs at B=64 429 tokens a second, the third 604)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Tanh};
use function Skein\setup_async;

$x = new Input('x', DType::Float32, ['batch', 4]);
$g = new Graph(['y' => new Tanh(new Add($x, 0.5))]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=100000', 'async_min_ns' => 0]);
$row = fn(int $k) => Buffer::fromString(pack('f*', $k, $k, $k, $k))->view(DType::Float32, [1, 4]);
$p->compute($g, ['x' => $row(0)]);
setup_async(fn($s) => Fiber::suspend($s));
$fibers = $streams = $got = [];
for ($k = 0; $k < 64; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k, &$got) { $got[$k] = $p->compute($g, ['x' => $row($k)])[0]->jsonSerialize()[0][0]; });
foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
/* Timing by nature: the cap goes to the rows waiting when a pass launches, so the largest pass depends on how many of the 64 callers have
 * queued when the first (lone) caller's pass ends. Starting the 64 fibers takes 14 to 23 ms on the Linux box; with passes of 20 ms the
 * first pass ended with 31 queued about one run in three (31 + 32 rows, round 104's gates, serially too), so the passes take 100 ms here
 * (all 64 arrive within the first), and the test runs in the serial pass. The bound is unchanged. */
$rows = $p->stats($g)['batching']['batch_rows'] ?? [];
echo "the largest pass: ", max(array_keys($rows)) >= 48 ? '48 rows or more' : json_encode($rows), "\n";
$ok = true;
foreach ($got as $k => $v) $ok = $ok && abs($v - tanh($k + 0.5)) < 1e-5;
var_dump(count($got) === 64 && $ok);
?>
--EXPECT--
the largest pass: 48 rows or more
bool(true)
