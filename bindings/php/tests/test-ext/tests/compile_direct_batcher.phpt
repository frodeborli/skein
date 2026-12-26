--TEST--
(compiler 4, item ii) A direct call of a batched graph whose shape is compiled on the compile thread runs through the graph's batcher once its plan is made: never while a pass of the batcher holds the device, and as one of its passes. The test backend test_static's option run_ms makes each run asynchronous, its completion that many ms later; the test backend counts the runs in flight. Before, such a call ran on its own beside the batcher's passes: two runs of one graph in flight at once, and a lease that was no pass of the batcher's
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add};
use function Skein\setup_async;

$q = new Project(backend: 'test_static', options: ['compile_ms' => 400, 'run_ms' => 150, 'async_min_ns' => 0]);
$gb = new Graph(['y' => new Add(new Input('x', DType::Float64, ['batch', 'n']), 1)]);
$rows = fn(int $n) => ['x' => Buffer::fromString(pack('e*', ...range(1, $n)))->view(DType::Float64, [1, $n])];
$q->compute($gb, $rows(4));   // (n = 4 compiled here, and run once: its runs go asynchronous from now on)
$q->compute($gb, $rows(4));
setup_async(fn($s) => Fiber::suspend($s));
$right = [];
$fibers = $streams = [];
// three fibers decoding at n = 4 (passes of the batcher, 150 ms each, asynchronous once their composition has run); after a's fifth call a
// fourth fiber asks for n = 8: compiled on the compile thread (400 ms) while the passes go on, its plan is there while a pass is in flight
$go = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
$work = [
    'a' => function () use ($q, $gb, $rows, $go) { for ($i = 0; $i < 20; $i++) { $q->compute($gb, $rows(4)); if ($i === 4) fwrite($go[1], 'x'); } },
    'b' => function () use ($q, $gb, $rows) { for ($i = 0; $i < 20; $i++) $q->compute($gb, $rows(4)); },
    'c' => function () use ($q, $gb, $rows) { for ($i = 0; $i < 20; $i++) $q->compute($gb, $rows(4)); },
    'new' => function () use ($q, $gb, $rows, $go) { Fiber::suspend($go[0]); fread($go[0], 1); for ($i = 0; $i < 2; $i++) $q->compute($gb, $rows(8)); },
];
foreach ($work as $k => $f) {
    $fibers[$k] = new Fiber(function () use ($f, $k, &$right) { $f(); $right[$k] = true; });
    $s = $fibers[$k]->start();
    if (!$fibers[$k]->isTerminated()) $streams[$k] = $s;
}
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) { echo "timeout\n"; break; }
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
\Skein\reset_async();
$st = $q->stats($gb)['batching'] ?? [];
echo "every call ended: ", count($right) === 4 ? 'yes' : json_encode($right), "\n";
$f = bgt_in_flight();
echo "runs of the graph in flight at once, at most: ", $f['max'], ($f['async_runs'] > 10 ? '' : " (only {$f['async_runs']} asynchronous runs)"), "\n";
echo "every run a pass of the batcher: ", ($st['passes'] ?? -1) === $q->memory()['leases'] ? 'yes' : json_encode(['passes' => $st['passes'] ?? null, 'leases' => $q->memory()['leases']]), "\n";
?>
--EXPECT--
every call ended: yes
runs of the graph in flight at once, at most: 1
every run a pass of the batcher: yes
