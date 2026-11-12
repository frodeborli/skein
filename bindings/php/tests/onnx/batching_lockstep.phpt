--TEST--
Dynamic batching, regression: two fibers that each make one call after another run in lockstep, every run both calls (a call that waited started alone the moment the run before ended, before the other fiber had made its next call: they leapfrogged in single-call runs)
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, matmul, tanh, set_waiter};

set_waiter(fn($stream) => Fiber::suspend($stream));
$n = 256;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 12; $i++) $y = tanh(add(matmul($y, $m), 0.01));
$g = (new Graph(['y' => $y]))->withBackend('onnxruntime', ['async_min_ns' => 0, 'providers' => ['cpu'], 'threads' => 1]);
$row = Buffer::fromString(pack('f*', ...array_fill(0, $n, 0.5)))->view(DType::Float32, [1, $n]);
$g->compute(['x' => $row]); $g->compute(['x' => $row]);   // (compiled, and asynchronous from here on)

$calls = 12;
foreach ([[0, 1], [1, 0]] as $order) {   // (the fibers resumed in either order)
    $before = $g->stats()['batching'];
    $fibers = $streams = [];
    foreach ([0, 1] as $k) {
        $fibers[$k] = new Fiber(function () use ($g, $row, $calls) { for ($i = 0; $i < $calls; $i++) $g->compute(['x' => $row]); });
        $streams[$k] = $fibers[$k]->start();
    }
    while ($fibers) {
        $rd = $streams; $w = $e = null;
        if (!stream_select($rd, $w, $e, 10)) exit("timeout\n");
        foreach ($order as $k) {
            if (!isset($rd[$k], $fibers[$k])) continue;
            $s = $fibers[$k]->resume();
            if ($fibers[$k]->isTerminated()) unset($fibers[$k], $streams[$k]); else $streams[$k] = $s;
        }
    }
    $st = $g->stats()['batching'];
    $paired = $st['coalesced_calls'] - $before['coalesced_calls'];
    echo 'order ', json_encode($order), ': calls in two-call runs: ', $paired >= 2 * ($calls - 1) ? 'all but the first' : "only $paired of " . 2 * $calls, "\n";
}
?>
--EXPECT--
order [0,1]: calls in two-call runs: all but the first
order [1,0]: calls in two-call runs: all but the first
