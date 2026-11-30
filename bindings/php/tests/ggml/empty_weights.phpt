--TEST--
ggml: a graph whose only captured tensors have no elements runs (ggml allocates no buffer for nothing: it was taken for out of memory, "no memory for the weights (needs 0.00 GB)")
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Concat, Graph, Input, Project};
$x = new Input('x', DType::Float32, [2, 2]);
$g = new Graph([new Concat([$x, T(DType::Float32, [0, 2])]), new Concat([T(DType::Float32, [0, 2]), $x * 2.0], 0)]);
$in = ['x' => T(DType::Float32, [2, 2], [1, 2, 3, 4])];
foreach (Skein\backends()['ggml'] as $name)
    echo $name, ': ', implode(' ', array_map('S', (new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, $in))), "\n";
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: Float32\[\[1\.0,2\.0\],\[3\.0,4\.0\]\] Float32\[\[2\.0,4\.0\],\[6\.0,8\.0\]\]\n?)+
