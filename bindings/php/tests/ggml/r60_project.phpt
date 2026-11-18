--TEST--
ggml, round 60: a recipe that says where it runs (add(backend:, options: device)) keeps its graph when the project's devices change (a budget set on its device): one graph, its counters going on, what it had moved off brought back by that graph
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\Exp;
$dev = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_contains($d, 'cpu') && !str_starts_with($d, 'ggml-rpc')))[0] ?? Skein\backends()['ggml'][0];
$x = new Input('x', DType::Float32, [2, 3]);
$in = ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3])];
$g = new Graph([new Exp($x) * 2.0]);
$p = new Project();
$p->add($g, name: 'pinned', backend: 'ggml', options: ['device' => $dev]);
$a = $p->compute($g, $in)[0]->to(Buffers\CpuDevice::get())->toArray();
$p->setBudget($dev, '1G');
$b = $p->compute($g, $in)[0]->to(Buffers\CpuDevice::get())->toArray();
echo 'same result: ', $a === $b ? 'yes' : 'no', "\n";
echo 'runs of its graph: ', array_sum(array_column($p->stats($g)['plans'], 'runs')), "\n";
echo 'graphs in the project: ', count($p->memory()['graphs']), "\n";
?>
--EXPECT--
same result: yes
runs of its graph: 2
graphs in the project: 1
