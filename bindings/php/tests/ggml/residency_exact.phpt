--TEST--
ggml: (residency) only what the device holds exactly becomes resident: a Float64 input (ggml holds Float64 values as Float32) keeps its values however many runs read it, and a tensor of a few bytes (a call, not a transfer; the copy to the device is an allocation, whose time says nothing of what a run spends crossing the link) stays in host memory (control.phpt's finite differences: a loop's h0 rounded to Float32 after its third run, 5e-4 off)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, Project, Sum};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 256 * 256;   // 512 KB of Float64
$v = 1.0 + 1e-9;   // (not representable in Float32)
$big = Buffer::fromString(pack('e*', ...array_fill(0, $n, $v)))->view(DType::Float64, [256, 256]);
$small = Buffer::fromString(pack('e*', ...array_fill(0, 9, $v)))->view(DType::Float64, [9]);
$g = new Graph(['y' => new Sum(new Cast(new Input('a', DType::Float64, [256, 256]), DType::Float32)), 'z' => new Sum(new Cast(new Input('s', DType::Float64, [9]), DType::Float32))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
for ($run = 0; $run < 8; $run++) $p->compute($g, ['a' => $big, 's' => $small]);
echo "the Float64 tensor is in host memory: ", $big->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
echo "its values are as they were: ", $big->toArray()[0][0] === $v ? 'yes' : 'NO ' . var_export($big->toArray()[0][0], true), "\n";
echo "the 72 bytes are in host memory: ", $small->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the Float64 tensor is in host memory: yes
its values are as they were: yes
the 72 bytes are in host memory: yes
