--TEST--
Round 97: with no GPU and no CPU device of another backend (no ggml or pjrt plugin; the test backend's devices are neither), the default project runs a graph that names no device on it, and explain() says so
--SKIPIF--
<?php if (!extension_loaded('skein') || array_intersect(['ggml', 'pjrt'], array_keys(Skein\backends()))) die('skip needs no ggml or pjrt plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType};
use Skein\{Graph, Input, MatMul, Project};
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [2, 3]), Tensor::fromArray([[1, 0], [0, 1], [1, 1]], DType::Float32))]);
[$y] = $g->compute(['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32)]);
echo json_encode($y->toArray()), ' on ', $y->buffer->device->name, "\n";
echo implode(',', array_map(fn($x) => $x['backend'], Project::default()->stats($g)['plans'])), "\n";
foreach (explode("\n", Project::default()->explain()) as $l) if (str_contains($l, 'names no device')) echo trim($l), "\n";
?>
--EXPECT--
[[4,5],[10,11]] on cpu
reference
a graph that names no device runs on: the reference backend (no GPU and no CPU device of another backend was found; a graph or a project that names a backend or device runs there, the reference backend too)
