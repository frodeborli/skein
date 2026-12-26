--TEST--
ggml: a run on a device other than its input's copies the input to host memory for that run; an output that is the input, written into its destination,
is the input's values. Before, the run's inputs kept the copy after it was freed: the destination was written from freed memory (a crash with memory of
4 MB, its own mapping, unmapped when freed) and an output that is an input was a view of a freed tensor (control.phpt's intermittent segfault in
view_of(), its parts placed on another device than their inputs when the GPU was short of memory)
--SKIPIF--
<?php
$d = Skein\backends()['ggml'] ?? [];
if (!in_array('ggml-cpu:0', $d, true) || !array_filter($d, fn($n) => !str_starts_with($n, 'ggml-cpu'))) echo 'skip needs ggml-cpu:0 and a GPU';
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Full, Project};
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($n) => !str_starts_with($n, 'ggml-cpu')))[0];
$n = 1 << 20;
$x = (new Project(backend: 'ggml', options: ['device' => $gpu]))->compute(new Full([$n], 2.0, DType::Float32));
echo "x on the GPU: ", $x->buffer->device->hostAccessible ? 'no' : 'yes', "\n";
$i = new Input('x', DType::Float32, [$n]);
$g = new Graph(['same' => $i, 'z' => $i * 3.0]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
$fresh = fn() => Buffer::fromString(str_repeat(pack('f', -1.0), $n))->view(DType::Float32, [$n]);
for ($k = 0; $k < 3; $k++) {
    [$d1, $d2] = [$fresh(), $fresh()];
    $p->computeInto($g, ['same' => $d1, 'z' => $d2], ['x' => $x]);
    $a = array_unique(unpack('f*', $d1->buffer->toString()));
    $b = array_unique(unpack('f*', $d2->buffer->toString()));
    echo "run $k: same ", json_encode(array_values($a)), ", z ", json_encode(array_values($b)), "\n";
    [$same, $z] = $p->compute($g, ['x' => $x]);   // (the results of a run: the output that is the input is that tensor)
    echo "run $k: same is x: ", $same === $x ? 'yes' : 'no', "\n";
}
?>
--EXPECT--
x on the GPU: yes
run 0: same [2], z [6]
run 0: same is x: yes
run 1: same [2], z [6]
run 1: same is x: yes
run 2: same [2], z [6]
run 2: same is x: yes
