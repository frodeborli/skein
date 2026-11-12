--TEST--
Dynamic batching, regression: a coalesced run's calls are woken only after the run is done (a call woken before it drained its channel, saw the run not done and waited for good: fibers hung under CPU load)
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, matmul, tanh, set_waiter};

set_waiter(fn($stream) => Fiber::suspend($stream));
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1))))->view(DType::Float32, [$n, $n]);
$y = $x;
for ($i = 0; $i < 4; $i++) $y = tanh(add(matmul($y, $m), 0.01));
$g = (new Graph(['y' => $y]))->withBackend('onnxruntime', ['async_min_ns' => 0, 'providers' => ['cpu'], 'threads' => 1]);
$row = Buffer::fromString(pack('f*', ...array_fill(0, $n, 0.5)))->view(DType::Float32, [1, $n]);
$g->compute(['x' => $row]);

// the CPU busy (a process per core), so that the backend's worker is preempted between its signals and the end of the run
$busy = [];
for ($i = 0, $nc = (int)(shell_exec('nproc') ?: 4); $i < $nc; $i++) $busy[] = proc_open([PHP_BINARY, '-n', '-r', 'while (true) {}'], [], $pipes);
$hung = 0; $rounds = 400;
try {
    for ($r = 0; $r < $rounds && !$hung; $r++) {
        $fibers = $streams = [];
        foreach (range(0, 3) as $k) {
            $fibers[$k] = new Fiber(function () use ($g, $row) { for ($i = 0; $i < 4; $i++) $g->compute(['x' => $row]); });
            $s = $fibers[$k]->start();
            if ($fibers[$k]->isTerminated()) unset($fibers[$k]); else $streams[$k] = $s;
        }
        while ($fibers) {
            $rd = $streams; $w = $e = null;
            if (!stream_select($rd, $w, $e, 5)) { $hung++; break; }
            foreach ($rd as $k => $_) {
                $s = $fibers[$k]->resume();
                if ($fibers[$k]->isTerminated()) unset($fibers[$k], $streams[$k]); else $streams[$k] = $s;
            }
        }
    }
} finally {
    foreach ($busy as $p) { proc_terminate($p, 9); proc_close($p); }
}
$st = $g->stats()['batching'];
echo 'hung: ', $hung ? "yes (round $r)" : 'no', '; coalesced: ', $st['coalesced_calls'] > $st['coalesced_runs'] ? 'yes' : 'no', "\n";
?>
--EXPECT--
hung: no; coalesced: yes
