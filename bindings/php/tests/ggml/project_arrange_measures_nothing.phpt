--TEST--
project (compiler round 8, decision 45): a project arranging its graphs under a budget asks each graph's placement for an estimate, under the project's lock. The estimate lays out each stage as it would be compiled, generated kernels formed; whether a kernel is formed is the cost model's answer, and a kernel never measured on this machine is measured by compiling and running it, which asks the project what the device has left: the same lock, and the process hung. An estimate measures nothing: the cost model's known answers, the kernel formed where it has none (SKEIN_KERNEL_NOCACHE=1: no answer is known)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_KERNEL_NOCACHE=1
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, Sigmoid, Softmax, Tanh};
$H = 384; $T = 64;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [$T, $H]); $r = new Input('r', DType::Float32, [$T, $H]);
$u = new Add(new Tanh($x), $r);
$g = new Graph(['y' => new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1)]);
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [$T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [$T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Project([$cuda => ['budget' => '2G'], 'ggml:ggml-cpu:0']);
$p->add($g, name: 'm', rank: 'normal', backend: 'auto', options: ['devices' => ["ggml:$cuda", 'ggml:ggml-cpu:0']]);
$out = $host($p->compute($g, $in)[0]);
$m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]) / max(1.0, abs($ref[$i])));
echo "arranged and run: ", $m <= 2e-5 ? 'as the reference' : "$m from the reference", "\n";
?>
--EXPECT--
arranged and run: as the reference
