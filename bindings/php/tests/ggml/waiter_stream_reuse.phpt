--TEST--
ggml: the waiter's stream of a job (round 88): on Linux one PHP stream per libskein eventfd, given again to later calls (not made and closed per call); a waiter that closes the stream it was given gets a new one at the next call; every result right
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
$pg = new Project(backend: 'ggml', options: ['async_min_ns' => 0, 'device' => Skein\backends()['ggml'][0]]);
$row = Buffer::fromString(pack('f*', ...array_fill(0, $n, 0.5)))->view(DType::Float32, [1, $n]);
$J = fn($t) => json_encode($t->to(Buffers\CpuDevice::get())->jsonSerialize());
$want = $J($pg->compute($g, ['x' => $row])[0]);
$ids = []; $close = false; $closed = 0;
Skein\setup_async(function ($s) use (&$ids, &$close, &$closed) {
    $ids[] = get_resource_id($s);
    $r = Fiber::suspend($s);
    if ($close) { fclose($s); $closed++; $close = false; }
    return $r;
});
$bad = 0; $calls = 0;
$f = new Fiber(function () use ($J, $pg, $g, $row, $want, &$bad, &$calls, &$close) {
    for ($j = 0; $j < 12; $j++) {
        $close = $j === 5;   // (the waiter of the sixth call closes its stream)
        if ($J($pg->compute($g, ['x' => $row])[0]) !== $want) $bad++;
        $calls++;
    }
});
$s = $f->start();
while (!$f->isTerminated()) {
    $r = [$s]; $w = $e = null;
    if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
    $s = $f->resume();
}
echo "$calls calls, $bad wrong, $closed stream closed by its waiter\n";
$distinct = count(array_unique($ids));
echo PHP_OS_FAMILY !== 'Linux' || count($ids) < 3 ? "streams: not checked\n" : ($distinct <= 2 ? "streams: reused\n" : "streams: $distinct for " . count($ids) . " waits\n");
?>
--EXPECTREGEX--
12 calls, 0 wrong, 1 stream closed by its waiter
streams: (reused|not checked)
