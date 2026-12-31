--TEST--
pjrt: with setup_async(), compute() and computeInto() inside a Fiber run on the plugin's own thread (round 27): the waiter is called with the job's stream while XLA computes (the fiber gives the thread back), and the results are the synchronous ones; the first run (the compile) stays synchronous; donation (computeInto in place) works asynchronously too
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input};
use function Skein\setup_async;
use Skein\{MatMul, Tanh};

$n = 1024;
mt_srand(3);
$a = Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-100, 100) / 1000, range(1, $n * $n))))->view(DType::Float32, [$n, $n]);
$x = new Input('x', DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 8; $i++) $y = new Tanh(new MatMul($y, $x));
$g = new Graph(['y' => $y]);
$pp = new Skein\Project(backend: 'pjrt', options: ['matmul_precision' => 'highest']);
$sync = $pp->compute($g, ['x' => $a])[0]->to(CpuDevice::get())->buffer->toString();   /* (also the compile: a later run is timed) */

/* the waiter gives the thread back (the fiber suspends with the job's stream) and the main loop resumes it when the stream is readable: other
 * work could run meanwhile. (Not "did other work run": whether XLA is still busy at the first look depends on the machine) */
$calls = 0;
setup_async(function ($stream) use (&$calls) { $calls++; Fiber::suspend($stream); });
$f = new Fiber(fn() => $pp->compute($g, ['x' => $a])[0]);
$s = $f->start();
$gaveBack = $f->isSuspended() && is_resource($s);
while (!$f->isTerminated()) { $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 30); $s = $f->resume(); }
$got = $f->getReturn()->to(CpuDevice::get())->buffer->toString();
echo 'async = sync: ', $got === $sync ? 'yes' : 'no', '; the waiter was called: ', $calls > 0 ? 'yes' : 'no', '; the fiber gave the thread back while XLA computed: ', $gaveBack ? 'yes' : 'no', "\n";

/* computeInto in place (donation), in a fiber */
$s = new Input('s', DType::Float32, [4]);
$u = new Graph(['s' => $s * 2.0 + 1.0]);
$pu = new Skein\Project(backend: 'pjrt', options: ['async_min_ns' => 0]);   /* (a small run: asynchronous anyway) */
$st = Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])->to(new Skein\pjrt\Device(Skein\backends()['pjrt'][0]));
$pu->computeInto($u, ['s' => $st], ['s' => $st]);
$calls = 0;
setup_async(function ($stream) use (&$calls) { $calls++; $r = [$stream]; $w = $e = null; stream_select($r, $w, $e, 30); });   /* (waits in place: these fibers are not resumed) */
for ($i = 0; $i < 3; $i++) (new Fiber(fn() => $pu->computeInto($u, ['s' => $st], ['s' => $st])))->start();
echo json_encode($st->to(CpuDevice::get())->toArray()), '; asynchronous runs: ', $calls, "\n";
\Skein\reset_async();
?>
--EXPECT--
async = sync: yes; the waiter was called: yes; the fiber gave the thread back while XLA computed: yes
[31,47,63,79]; asynchronous runs: 3
