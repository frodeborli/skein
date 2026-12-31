--TEST--
ggml-cuda (compiler 4): the gradient of a softmax from its result, and the widening of its dy, are the plugin's own steps where its kernel recomputes y from x and the rows' statistics (vis_softmax_grad): fusion leaves them. Once fusion's memory rule counted casts, a generated kernel took the widening and the gradient (measured as fast as its operations), and y was held for it: the chess step 150 -> 182 ms, its working memory 8.2 -> 10.2 GB. Here every group the backend claims is a kernel (SKEIN_FUSE_MEASURE=0): y still recomputed for the gradient, the reference's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, Mul, Softmax, Sum};
$S = [2, 4, 64, 64];
$s = new Input('s', DType::BFloat16, $S); $t = new Input('t', DType::BFloat16, $S);
$y = new Cast(new Softmax(new Cast($s, DType::Float32)), DType::BFloat16);
[$ds] = Skein\grad(new Sum(new Cast(new Mul($y, $t), DType::Float32)), [$s]);
$g = new Graph(['ds' => $ds]);
$in = ['s' => vis_rand($S, 1.0, DType::BFloat16), 't' => vis_rand($S, 1.0, DType::BFloat16)];
$want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = vis_flat($p->compute($g, $in)[0]);
$scale = max(array_map('abs', $want)); $worst = 0.0;
foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
$rec = 0;
foreach ($p->stats($g)['plans'] as $pl) $rec += $pl['backend_info']['kernels']['softmax_recomputed'] ?? 0;
echo $worst <= 1e-2 ? "the reference's values" : sprintf("%.3g of the largest off%s", $worst, vis_seed()), ", y recomputed for the gradient: ", $rec ? 'yes' : 'no', "\n";   /* (BFloat16: 2^-8) */
?>
--EXPECT--
the reference's values, y recomputed for the gradient: yes
