--TEST--
(compiler 4, item ii) A run whose shape is not compiled yet, from a fiber with a waiter, is compiled on libskein's compile thread: the fiber waits there and the PHP thread goes on with the other fibers. A run of a shape compiled before finishes while the new shape compiles (it is found without the graph's lock), and two fibers asking for the same new shape at once make one compile. The test backend test_static has static shapes (a plan per shape) and its option compile_ms makes each compile take that long. Before, the compile ran on the calling thread under the graph's lock and every fiber waited for it
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Mul};
use function Skein\setup_async;

$p = new Project(backend: 'test_static', options: ['compile_ms' => 1000]);
$g = new Graph(['y' => new Add(new Mul(new Input('x', DType::Float64, ['n']), 2), 1)]);
$in = fn(int $n) => ['x' => Buffer::fromString(pack('e*', ...range(1, $n)))->view(DType::Float64, [$n])];
$ok = fn($r, int $n) => $r->toArray() == [1.0, 1.0, 0.0];   // (the test backend: [the sum of the first elements of the inputs, the inputs, the params])
$p->compute($g, $in(4));   // (n = 4 compiled here: no fiber, on this thread)
$c0 = bgt_stats()['compiles'];

setup_async(fn($s) => Fiber::suspend($s));
$t0 = hrtime(true);
$ms = fn() => intdiv(hrtime(true) - $t0, 1000000);
$end = $right = [];
$work = [
    'new' => fn() => $ok($p->compute($g, $in(8))[0], 8),
    'same new' => fn() => $ok($p->compute($g, $in(8))[0], 8),
    'compiled' => function () use ($p, $g, $in, $ok) { $all = true; for ($i = 0; $i < 5; $i++) $all = $all && $ok($p->compute($g, $in(4))[0], 4); return $all; },
];
$fibers = $streams = [];
foreach ($work as $k => $f) {
    $fibers[$k] = new Fiber(function () use ($k, $f, &$end, &$right, $ms) { $right[$k] = $f(); $end[$k] = $ms(); });
    $s = $fibers[$k]->start();
    if (!$fibers[$k]->isTerminated()) $streams[$k] = $s;
}
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) { echo "timeout\n"; break; }
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
echo "every result right: ", count($right) === 3 && !in_array(false, $right, true) ? 'yes' : json_encode($right), "\n";
echo "the compiled shape's runs ended before the new shape's compile: ", $end['compiled'] < 500 && $end['compiled'] < $end['new'] ? 'yes' : json_encode($end), "\n";
echo "the new shape's runs waited for its compile: ", $end['new'] >= 950 && $end['same new'] >= 950 ? 'yes' : json_encode($end), "\n";
echo "compiles for the new shape: ", bgt_stats()['compiles'] - $c0, "\n";
\Skein\reset_async();

// Project::compileInBackground(): the calling thread goes on; a compile not begun yet is dropped by cancel(); a run of a compiled shape compiles nothing
$c1 = bgt_stats()['compiles'];
$t1 = hrtime(true);
$a = $p->compileInBackground($g, $in(32));
$b = $p->compileInBackground($g, $in(64));
$b->cancel();
echo "returned at once: ", (hrtime(true) - $t1) / 1e6 < 500 && !$a->done() ? 'yes' : 'no', "\n";
$a->wait();
echo "the first compiled: ", $a->done() ? 'yes' : 'no', "; the cancelled one: ";
try { $b->wait(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ": ", $e->getMessage(), "\n"; }
$p->compute($g, $in(32));
echo "compiles: ", bgt_stats()['compiles'] - $c1, "\n";

// a run that waits for its plan goes before compiles asked ahead (the 35B's first decode step waited behind five queued piece sizes): three
// shapes queued ahead (1 s each), then a run of a new shape in a fiber: it waits for the compile in progress and its own, about 2 s, not 4
$ahead = [$p->compileInBackground($g, $in(16)), $p->compileInBackground($g, $in(17)), $p->compileInBackground($g, $in(18))];
usleep(100000);   // (the first has begun)
setup_async(fn($s) => Fiber::suspend($s));
$t2 = hrtime(true);
$f = new Fiber(fn() => $ok($p->compute($g, $in(19))[0], 19));
for ($s = $f->start(); !$f->isTerminated(); $s = $f->resume()) { $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 30); }
$waited = (hrtime(true) - $t2) / 1e6;
echo "the run went before the compiles asked ahead: ", $f->getReturn() && $waited < 2700 ? 'yes' : "no ($waited ms)", "\n";
foreach ($ahead as $x) $x->wait();
\Skein\reset_async();

// a direct call (a graph whose rows are batched, a call that fits a pass) of a new shape: compiled on the compile thread too (the 35B's first
// prompt, 5.7 s on the caller's thread, every stream waiting); a call of a shape compiled before ends first
$q = new Project(backend: 'test_static', options: ['compile_ms' => 1000, 'async_min_ns' => 0]);
$gb = new Graph(['y' => new Add(new Input('x', DType::Float64, ['batch', 'n']), 1)]);
$rows = fn(int $n) => ['x' => Buffer::fromString(pack('e*', ...range(1, $n)))->view(DType::Float64, [1, $n])];
$q->compute($gb, $rows(4));
setup_async(fn($s) => Fiber::suspend($s));
$t3 = hrtime(true);
$end = [];
$fibers = $streams = [];
foreach (['new' => 8, 'compiled' => 4] as $k => $n) {
    $fibers[$k] = new Fiber(function () use ($q, $gb, $rows, $n, $k, &$end, $t3) { $q->compute($gb, $rows($n)); $end[$k] = intdiv(hrtime(true) - $t3, 1000000); });
    $s = $fibers[$k]->start();
    if (!$fibers[$k]->isTerminated()) $streams[$k] = $s;
}
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) { echo "timeout\n"; break; }
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
echo "batched: ", isset($q->stats($gb)['batching']) ? 'yes' : 'no', "; a direct call's new shape compiled off the thread, the compiled shape's call ended first: ", ($end['compiled'] ?? 9999) < 500 && ($end['new'] ?? 0) >= 950 ? 'yes' : json_encode($end), "\n";
\Skein\reset_async();
?>
--EXPECT--
every result right: yes
the compiled shape's runs ended before the new shape's compile: yes
the new shape's runs waited for its compile: yes
compiles for the new shape: 1
returned at once: yes
the first compiled: yes; the cancelled one: Error: cancelled before its plan was compiled
compiles: 1
the run went before the compiles asked ahead: yes
batched: yes; a direct call's new shape compiled off the thread, the compiled shape's call ended first: yes
