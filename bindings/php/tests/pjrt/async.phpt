--TEST--
pjrt: with set_waiter(), compute() and computeInto() inside a Fiber run on the plugin's own thread (round 27): the waiter is called with the job's stream while XLA computes, other work runs meanwhile, and the results are the synchronous ones; the first run (the compile) stays synchronous; donation (computeInto in place) works asynchronously too
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input};
use function Skein\{matmul, tanh, set_waiter};

$n = 1024;
mt_srand(3);
$a = Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-100, 100) / 1000, range(1, $n * $n))))->view(DType::Float32, [$n, $n]);
$x = new Input('x', DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 8; $i++) $y = tanh(matmul($y, $x));
$g = (new Graph(['y' => $y]))->withBackend('pjrt', ['precision' => 'highest']);
$sync = $g->compute(['x' => $a])[0]->to(CpuDevice::get())->buffer->toString();   /* (also the compile: a later run is timed) */

$calls = 0; $work = 0;
set_waiter(function ($stream) use (&$calls, &$work) {
    $calls++;
    $r = [$stream]; $w = $e = null;
    while (stream_select($r, $w, $e, 0) === 0) { $work++; usleep(200); $r = [$stream]; }   /* the other work: here, counting */
});
$f = new Fiber(fn() => $g->compute(['x' => $a])[0]);
$f->start();
$got = $f->getReturn()->to(CpuDevice::get())->buffer->toString();
echo 'async = sync: ', $got === $sync ? 'yes' : 'no', '; the waiter was called: ', $calls > 0 ? 'yes' : 'no', '; work done while XLA computed: ', $work > 0 ? 'yes' : 'no', "\n";

/* computeInto in place (donation), in a fiber */
$s = new Input('s', DType::Float32, [4]);
$u = (new Graph(['s' => $s * 2.0 + 1.0]))->withBackend('pjrt', ['async_min_ns' => 0]);   /* (a small run: asynchronous anyway) */
$st = Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])->to(new Skein\pjrt\Device(Skein\backends()['pjrt'][0]));
$u->computeInto(['s' => $st], ['s' => $st]);
$calls = 0;
for ($i = 0; $i < 3; $i++) (new Fiber(fn() => $u->computeInto(['s' => $st], ['s' => $st])))->start();
echo json_encode($st->to(CpuDevice::get())->toArray()), '; asynchronous runs: ', $calls, "\n";
set_waiter(null);
?>
--EXPECT--
async = sync: yes; the waiter was called: yes; work done while XLA computed: yes
[31,47,63,79]; asynchronous runs: 3
