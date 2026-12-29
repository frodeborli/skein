--TEST--
ggml-cuda: a guarded plan's deferred runs read while the host waits for them from two threads (a run's own call, the waiter thread of Skein\is_ready() and ready(), a read of a result, the guard tensors freed) never deadlock: 400 rounds of 24 queued runs, a ready() and a host read of each result, finish
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, MatMul, Mul, Project, Take};

$dev = new Skein\ggml\Device('ggml-cuda:0');
$n = 256;
$w = Buffer::fromString(str_repeat(pack('g*', 0.0003, 0.0004, 0.0005, 0.0006), $n * $n / 4))->view(DType::Float32, [$n, $n])->to($dev);
$table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2])->to($dev);
$ids = new Input('ids', DType::Int64, [3]);
$x = new Input('x', DType::Float32, [$n, $n]);
$wi = new Input('w', DType::Float32, [$n, $n]);
$y = new MatMul(new MatMul($x, $wi), $wi);
$g = new Graph(['y' => $y, 'rows' => new Take(new Input('table', DType::Float32, [12, 2]), new Mul($ids, $ids))]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$idv = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])->to($dev);
$good = $idv([1, 2, 3]);
$start = Buffer::fromString(str_repeat(pack('g*', 1.0, 2.0, 3.0, 4.0), $n * $n / 4))->view(DType::Float32, [$n, $n])->to($dev);
$yd = $start->to($dev);
$rd = Buffer::fromString(str_repeat("\0", 24))->view(DType::Float32, [3, 2])->to($dev);
$run = fn() => $p->computeInto($g, ['y' => $yd, 'rows' => $rd], ['x' => $start, 'w' => $w, 'table' => $table, 'ids' => $good]);
$run(); $run();
$was = Skein\defer_runs(true);
for ($round = 0; $round < 400; $round++) {
    for ($k = 0; $k < 24; $k++) { $run(); Skein\is_ready($rd); }   // (is_ready() hands the run's event to the waiter thread, which reads the guard flags while this thread queues the next run)
    Skein\ready($rd);
    $rd->to(CpuDevice::get());
}
Skein\defer_runs($was);
echo "done\n";
?>
--EXPECT--
done
