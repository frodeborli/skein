--TEST--
ggml: a result computed into a destination in the device's memory is written there (the device addresses of two Vulkan buffers can be equal: the plugin took the destination for the result itself and skipped the copy)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
foreach (Skein\backends()['ggml'] as $name) {
    $d = new Skein\ggml\Device($name);
    $x = new Input('x', DType::Float32, [4]);
    $g = new Graph(['y' => $x * 2.0]);
    $dst = Buffer::fromString(str_repeat("\0", 16))->view(DType::Float32, [4])->to($d);
    (new Project(backend: 'ggml', options: ['device' => $name]))->computeInto($g, ['y' => $dst], ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4])]);
    echo $name, ': ', json_encode(array_values(unpack('g*', $dst->to(CpuDevice::get())->buffer->toString()))), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: \[2,4,6,8\]\n?)+
