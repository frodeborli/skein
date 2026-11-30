--TEST--
ggml (0.1.0-beta1, ext-buffers C API 4): a result on a GPU stays there and PHP reads it through a host copy: element access, toArray(), toString() and to() download it once (explain() counts it); a PHP write is uploaded before the next run reads the tensor; a computeInto() or copy_into() into it makes the copy stale (read again, the new values); in a fiber with setup_async(), a read of a result a deferred run still writes waits through the readable closure
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc') && $d !== 'ggml-cpu:0')) die('skip needs a ggml GPU device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType, CpuDevice};
use Skein\{Graph, Input, MatMul, Add, Project};
function counts(): array {
    $t = Project::default()->explain();
    return [preg_match('/downloaded once each into a host copy: (\d+) tensors/', $t, $a) ? (int)$a[1] : 0, preg_match('/uploaded before the next run: (\d+) tensors/', $t, $b) ? (int)$b[1] : 0];
}
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc') && $d !== 'ggml-cpu:0'))[0];
$p = new Project("ggml:$gpu");
$f32 = fn(array $a) => Tensor::fromArray($a, DType::Float32);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [2, 3]), $f32([[1, 0], [0, 1], [1, 1]]))]);
[$y] = $p->compute($g, ['x' => $f32([[1, 2, 3], [4, 5, 6]])]);
echo 'on the GPU: ', var_export($y->buffer->device->name === $gpu && !$y->buffer->isHostAccessible(), true), "\n";

[$d0, $u0] = counts();
echo json_encode($y->toArray()), ' ', $y[1][0], ' ', json_encode(array_values(unpack('g*', $y->buffer->toString()))), ' ', json_encode($y->to(CpuDevice::get())->toArray()), "\n";
foreach ($y as $row) foreach ($row as $v) $sum = ($sum ?? 0) + $v;
echo "sum $sum, downloads: ", counts()[0] - $d0, "\n";

$y[0][0] = 100.0;   // a PHP write: into the host copy
$add = new Graph(['z' => new Add(new Input('a', DType::Float32, [2, 2]), 1.0)]);
[$z] = $p->compute($add, ['a' => $y]);
echo 'a run reads the write: ', json_encode($z->toArray()), ', uploads: ', counts()[1] - $u0, "\n";   // ($z is a GPU result too: its read is a download)
[$z] = $p->compute($add, ['a' => $y]);
echo 'uploaded once: ', counts()[1] - $u0, "\n";

$p->computeInto($g, ['y' => $y], ['x' => $f32([[1, 1, 1], [2, 2, 2]])]);   // a run writes it: the host copy is stale
echo 'after computeInto: ', json_encode($y->toArray()), ', downloads: ', counts()[0] - $d0, "\n";
Skein\copy_into($y, $f32([[7, 8], [9, 10]]));
echo 'after copy_into: ', json_encode($y->toArray()), ', downloads: ', counts()[0] - $d0, "\n";

// a fiber reads a result that a deferred run still writes: it waits through the readable closure, the event loop runs meanwhile
$n = 512;
$big = Tensor::fromArray(array_fill(0, $n, array_fill(0, $n, 0.0)), DType::Float32)->to(new Skein\ggml\Device($gpu));
$h = new Input('x', DType::Float32, [$n, $n]);
for ($i = 0; $i < 16; $i++) $h = new MatMul($h, $f32(array_fill(0, $n, array_fill(0, $n, 1.0 / $n))));
$gb = new Graph(['y' => $h]);
$x = Tensor::fromArray(array_fill(0, $n, array_fill(0, $n, 2.0)), DType::Float32);
$p->computeInto($gb, ['y' => $big], ['x' => $x]);   // (compiled: the next run is the timed one)
$waited = 0;
Skein\setup_async(function ($stream) use (&$waited) { $waited++; Fiber::suspend($stream); });
$was = Skein\defer_runs(true);
$p->computeInto($gb, ['y' => $big], ['x' => $f32(array_fill(0, $n, array_fill(0, $n, 3.0)))]);
Skein\defer_runs($was);
$fiber = new Fiber(fn() => $big[0][0]);
$loops = 0;
$s = $fiber->start();
while (!$fiber->isTerminated()) {
    $loops++;
    $r = [$s]; $w = $e = null;
    stream_select($r, $w, $e, 10);
    $s = $fiber->resume();
}
Skein\reset_async();
echo 'fiber read: ', round($fiber->getReturn(), 3), ', it waited in the closure or the run was done: ', var_export($waited === $loops, true), "\n";
?>
--EXPECT--
on the GPU: true
[[4,5],[10,11]] 10 [4,5,10,11] [[4,5],[10,11]]
sum 30, downloads: 1
a run reads the write: [[101,6],[11,12]], uploads: 1
uploaded once: 1
after computeInto: [[2,2],[4,4]], downloads: 3
after copy_into: [[7,8],[9,10]], downloads: 4
fiber read: 3, it waited in the closure or the run was done: true
