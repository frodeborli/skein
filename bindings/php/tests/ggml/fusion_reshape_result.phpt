--TEST--
ggml-cuda (compiler 4): a reshape of a fused value that only readers outside the kernel read is a view of the kernel's result, not a result of its own. As one, it had other rows than the value ([batch, tokens, features] against rows x features) and the group was refused: a Linear's weight gradient reads its input so, and the chess step's GELU of each MLP ran alone, 12 times a step (speed.php 18.0 -> 19.4 ms). Here x + b, its GELU read as it is and reshaped by a product: one generated kernel, the reference's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Gelu, Graph, Input, MatMul, Reshape};
$x = new Input('x', DType::Float32, [4, 33, 64]); $b = new Input('b', DType::Float32, [64]); $w = new Input('w', DType::Float32, [64, 48]);
$h = new Gelu($x + $b);
$g = new Graph(['h' => $h, 'y' => new MatMul(new Reshape($h, [132, 64]), $w)]);
$in = ['x' => vis_rand([4, 33, 64], 2.0), 'b' => vis_rand([64]), 'w' => vis_rand([64, 48])];
$want = array_map('vis_flat', (new Skein\Project(backend: 'reference'))->compute($g, $in));
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], prefer: 'accuracy');
$got = array_map('vis_flat', $p->compute($g, $in));
$bad = 0;
foreach ($want as $k => $wv) {
    $scale = max(array_map('abs', $wv)); $worst = 0.0;
    foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
    if ($worst > 1e-5) { $bad++; printf("output %d: %.3g of the largest%s\n", $k, $worst, vis_seed()); }
}
$plan = $p->plan($g); $gen = 0;
array_walk_recursive($plan, function ($v, $k) use (&$gen) { if ($k === 'gen_kernels') $gen += $v; });
echo $bad ? "$bad outputs off" : "the reference's values", ", ", $gen === 1 ? 'one generated kernel' : "$gen generated kernels", "\n";
?>
--EXPECT--
the reference's values, one generated kernel
