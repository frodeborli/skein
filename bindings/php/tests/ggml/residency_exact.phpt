--TEST--
ggml: (residency) a Float64 input (ggml holds Float64 values as Float32) keeps its values however many runs read it (control.phpt's finite differences: a loop's h0 rounded to Float32 after its third run, 5e-4 off) and stays on the host; a few bytes read by every run live on the device with the rest, as a model's biases do (what residency costs is memory, not time), and a batch made new each run never does
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Project, Sum};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
// 1. Float64: held as Float32 on the device, so never made resident there
$n = 256 * 256;   // 512 KB of Float64
$v = 1.0 + 1e-9;   // (not representable in Float32)
$big = Buffer::fromString(str_repeat(pack('e', $v), $n))->view(DType::Float64, [256, 256]);
$g = new Graph(['y' => new Sum(new Cast(new Input('a', DType::Float64, [256, 256]), DType::Float32))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 8; $run++) $p->compute($g, ['a' => $big]);
echo "the Float64 tensor is in host memory: ", $big->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
echo "its values are as they were: ", $big->toArray()[0][0] === $v ? 'yes' : 'NO ' . var_export($big->toArray()[0][0], true), "\n";
// 2. a tiny Float32 tensor read by every run, beside a batch made new each run: the tensor lives on the device, as a model's biases do (what residency costs is memory, not time:
//    a run of milliseconds no longer decides it); the batches, a new tensor each run, never do
$k = 2048;
$s = Buffer::fromString(pack('f*', ...array_fill(0, 18, 1.0)))->view(DType::Float32, [18]);
$xi = new Input('x', DType::Float32, [$k, $k]);
$h = new Graph(['y' => new Sum(new MatMul($xi, $xi)) + new Sum(new Input('s', DType::Float32, [18]))]);
$q = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 8; $run++) {
    $x = Buffer::fromString(str_repeat(pack('f', 0.001), $k * $k))->view(DType::Float32, [$k, $k]);   // (a new one each run: a batch)
    $q->compute($h, ['x' => $x, 's' => $s]);
}
echo "the 72 bytes are on the device: ", $s->buffer->isHostAccessible() ? 'NO' : 'yes', "\n";
echo "the last batch is in host memory: ", $x->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the Float64 tensor is in host memory: yes
its values are as they were: yes
the 72 bytes are on the device: yes
the last batch is in host memory: yes
