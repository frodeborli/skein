--TEST--
ggml-cuda (compiler 4): an autocast product's operands are rounded to BFloat16 by the plugin's vectorised conversion (four values a thread where aligned; one where not, and the tail): the product of Float32 values at 'medium' has the bits of the product of the same values rounded to BFloat16 first, for aligned operands, a row count whose values are not a multiple of four, and a view that starts at an odd offset
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, MatMul, Slice};
$round = fn($v) => new Cast(new Cast($v, DType::BFloat16), DType::Float32);
// [name, rows of a (and its first row), K, N]
foreach ([['aligned', 128, 0, 256, 192], ['a tail', 65, 0, 67, 70], ['an odd offset', 70, 1, 67, 65]] as [$name, $M, $from, $K, $N]) {
    $in = ['a' => vis_rand([$M + $from, $K]), 'b' => vis_rand([$K, $N], 0.5)];
    $A = new Input('a', DType::Float32, [$M + $from, $K]); $B = new Input('b', DType::Float32, [$K, $N]);
    $a = new Slice($A, [[$from, $from + $M], [0, $K]]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = vis_flat($p->compute(new Graph(['y' => new MatMul($a, $B)]), $in)[0]);
    $want = vis_flat($p->compute(new Graph(['y' => new MatMul($round($a), $round($B))]), $in)[0]);
    echo "$name: ", $got === $want ? 'the bits of the rounded operands\' product' : 'differs', "\n";
}
?>
--EXPECT--
aligned: the bits of the rounded operands' product
a tail: the bits of the rounded operands' product
an odd offset: the bits of the rounded operands' product
