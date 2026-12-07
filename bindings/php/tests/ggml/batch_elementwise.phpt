--TEST--
Batching (archs round 7): an elementwise operation of the rows keeps the rows of a batch apart: clamp (gpt-oss's SwiGLU limits) was not known to, and a graph with one never batched (the decode of the 20b ran at 98 tokens/s for 8 sequences, below its 109 for one)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip needs php-skein'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Clamp, Silu, Gelu, Softplus, Sigmoid};

$n = 8;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37), range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$row = Buffer::fromString(pack('f*', ...range(1, $n)))->view(DType::Float32, [1, $n]);
$ops = ['clamp both' => fn($y) => new Clamp($y, -0.5, 0.5), 'clamp min' => fn($y) => new Clamp($y, -0.5, null), 'clamp max' => fn($y) => new Clamp($y, null, 0.5),
    'silu' => fn($y) => new Silu($y), 'gelu' => fn($y) => new Gelu($y), 'softplus' => fn($y) => new Softplus($y), 'sigmoid' => fn($y) => new Sigmoid($y)];
foreach ($ops as $name => $f) {
    $g = new Graph(['y' => $f(new MatMul($x, $m))]);
    $p = new Project(backend: 'reference', maxBatch: 8);
    $p->compute($g, ['x' => $row]);
    $b = $p->stats($g)['batching'];
    echo $name, ': ', $b['enabled'] ? 'batches' : 'does not: ' . ($b['reason'] ?? '?'), "\n";
}
?>
--EXPECT--
clamp both: batches
clamp min: batches
clamp max: batches
silu: batches
gelu: batches
softplus: batches
sigmoid: batches
