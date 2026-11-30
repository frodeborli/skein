--TEST--
ggml: a plan whose first run computed its result into a destination, later run without one after another plan grew the device's shared buffer, computes in the graph's new memory (the result kept its place in the freed buffer: CUDA "invalid argument", a crash or stale values; skein-std's DeviceLoopTest after the default-project tests)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType, Tensor};
use Skein\{Graph, Input, Project};
$f32 = fn(array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [count($v)]);
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    $x = new Input('x', DType::Float32, [4]);
    $a = new Graph(['y' => $x * 2.0 + 1.0]);
    $dst = $f32([0, 0, 0, 0])->to(new Skein\ggml\Device($name));
    $p->computeInto($a, ['y' => $dst], ['x' => $f32([1, 2, 3, 4])]);   // its first run: the result computed in the destination
    $r = [json_encode($dst->toArray())];
    $r[] = json_encode($p->compute($a, ['x' => $f32([2, 3, 4, 5])])[0]->toArray());   // placed in the shared buffer
    $n = 1 << 22;   // another plan, whose values need more of the shared buffer than it has: a larger one, the old freed
    $z = new Input('z', DType::Float32, [$n]);
    $big = $p->compute(new Graph(['s' => new Skein\Max((($z * 3.0) + 1.0) * ($z * 2.0) + $z)]), ['z' => Tensor::fromArray(array_fill(0, $n, 1.0), DType::Float32)])[0];
    $r[] = $big->toArray();
    for ($i = 0; $i < 3; $i++) $r[] = json_encode($p->compute($a, ['x' => $f32([5 + $i, 6, 7, 8])])[0]->toArray());
    echo $name, ': ', implode(' ', $r), "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: \[3,5,7,9\] \[5,7,9,11\] 9 \[11,13,15,17\] \[13,13,15,17\] \[15,13,15,17\]\n?)+
