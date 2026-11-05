--TEST--
CUDA: the device cuda:N, transfers, computeInto() into GPU memory (skipped without a GPU build and a GPU)
--SKIPIF--
<?php
if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)');
if (!in_array('cuda:0', Skein\backends()['onnxruntime'] ?? [], true)) die('skip no CUDA device');
?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input};
use function Skein\{add, mul};

$dev = new Skein\onnx\CudaDevice(0);
echo $dev->name, "\n";
$h = T(DType::Float32, [4], [1, 2, 3, 4]);
$d = $h->to($dev);
echo $d->buffer->device->name, ' ', var_export($d->buffer->isHostAccessible(), true), "\n";
try { $d[0]; } catch (Error $e) { echo "not host accessible\n"; }
echo S($d->to(CpuDevice::get())), "\n";

$x = new Input('x', DType::Float32, [null]);
$g = (new Graph(['y' => add(mul($x, 2), 1)]))->withBackend('onnxruntime', ['providers' => ['cuda', 'cpu']]);
$out = T(DType::Float32, [4])->to($dev);
$g->computeInto(['y' => $out], ['x' => $d]);   // from GPU memory into GPU memory
echo S($out->to(CpuDevice::get())), "\n";
$g->computeInto(['y' => $d], ['x' => $d]);     // over its own input
echo S($d->to(CpuDevice::get())), "\n";
[$y] = $g->compute(['x' => $h]);               // from the host: the result stays on the GPU
echo $y->buffer->device->name, ' ', S($y->to(CpuDevice::get())), "\n";
?>
--EXPECT--
cuda:0
cuda:0 false
not host accessible
Float32[1.0,2.0,3.0,4.0]
Float32[3.0,5.0,7.0,9.0]
Float32[3.0,5.0,7.0,9.0]
cuda:0 Float32[3.0,5.0,7.0,9.0]
