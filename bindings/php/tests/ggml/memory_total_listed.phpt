--TEST--
ggml-cuda (compiler 4): the card's memory as the plugin lists it without a CUDA context (NVML) is what a context can use: cudaMemGetInfo's total once the context has started, in the same process (NVML's first total has what the driver reserves: 24576 MiB on the 3090 for CUDA's 24116, and the device profile's key changed with it, cand49); the listing is the same before and after
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
extension=ffi
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$listed = function () { foreach (Skein\devices() as $d) if (($d['name'] ?? '') === 'ggml-cuda:0') return $d['memory_bytes'] ?? null; return null; };
$before = $listed();
$x = Buffer::fromString(str_repeat(pack('g', 0.5), 64 * 64))->view(DType::Float32, [64, 64]);
(new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute(new Graph(['y' => new MatMul(new Input('x', DType::Float32, [64, 64]), new Input('w', DType::Float32, [64, 64]))]), ['x' => $x, 'w' => $x]);
$cu = FFI::cdef('int cudaMemGetInfo(size_t *free, size_t *total);', 'libcudart.so.12');   /* (the primary context ggml-cuda made) */
$fr = $cu->new('size_t'); $tot = $cu->new('size_t');
$rc = $cu->cudaMemGetInfo(FFI::addr($fr), FFI::addr($tot));
echo "listed before the context: ", $before === $tot->cdata ? "CUDA's total" : "$before, CUDA's $tot->cdata (rc $rc)", "\n";
echo "listed after: ", $listed() === $before ? 'the same' : (string)$listed(), "\n";
?>
--EXPECT--
listed before the context: CUDA's total
listed after: the same
