--TEST--
ggml: the waiter with fibers that enter and leave it in any order: every compute() of a fiber goes through the waiter (regression: the marker of the fiber whose waiter runs was saved and restored like a stack; a fiber that left was still marked, and its later calls ran synchronously: a chat server's calls stopped coalescing). The fibers wait for something else between their calls, as an HTTP handler waits for its socket
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, MatMul, Tanh};

$n = 256;
$x = new Input('x', DType::Float32, [1, $n]);
$m = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 16; $i++) $y = new Tanh(new Add(new MatMul($y, $m), 0.01));
$g = new Graph(['y' => $y]);
$pg = new Project(backend: 'ggml', options: ['async_min_ns' => 0, 'device' => Skein\backends()['ggml'][0]]);   // (no batch axis: each call its own run)
$row = Buffer::fromString(pack('f*', ...array_fill(0, $n, 0.5)))->view(DType::Float32, [1, $n]);
$pg->compute($g, ['x' => $row]);
$waits = [];
Skein\setup_async(function ($s) use (&$waits) { $waits[spl_object_id(Fiber::getCurrent())] = true; return Fiber::suspend($s); });
$calls = $waited = 0;
$fibers = [];
for ($k = 0; $k < 2; $k++) $fibers[$k] = new Fiber(function () use ($pg, $g, $row, &$waits, &$calls, &$waited) {
    for ($j = 0; $j < 4; $j++) {
        $id = spl_object_id(Fiber::getCurrent());
        unset($waits[$id]);
        $pg->compute($g, ['x' => $row]);
        $calls++;
        if (isset($waits[$id])) $waited++;
        Fiber::suspend($GLOBALS['ready'][0]);   // (suspended outside the waiter: an HTTP handler waiting for its socket)
    }
});
$GLOBALS['ready'] = stream_socket_pair(STREAM_PF_UNIX, STREAM_SOCK_STREAM, STREAM_IPPROTO_IP);
fwrite($GLOBALS['ready'][1], 'x');   // (always readable)
$streams = [];
foreach ($fibers as $k => $f) $streams[$k] = $f->start();
// resume in the order of entry (not its reverse): 0 leaves the waiter, finishes its call and waits for something else, then 1 leaves
while ($fibers) {
    foreach (array_keys($fibers) as $k) {
        $r = [$streams[$k]]; $w = $e = null;
        if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
        $streams[$k] = $fibers[$k]->resume();
        if ($fibers[$k]->isTerminated()) unset($fibers[$k], $streams[$k]);
    }
}
echo "$waited of $calls calls waited through the waiter\n";
?>
--EXPECT--
8 of 8 calls waited through the waiter
