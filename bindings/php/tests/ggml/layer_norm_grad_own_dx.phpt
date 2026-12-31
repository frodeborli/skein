--TEST--
ggml-cuda (compiler 4): layer_norm_grad's dx is the plugin's own kernel's (vis_ln_grad, with the residual add as its epilogue): the result's step is the backend's own, no generated kernel takes it. A generated kernel took dx with its widenings once a norm gradient's row result could be a member, the plugin's kernel ran for dw and db anyway, and the add ran apart: the chess step 150.5 -> 155 ms. Here every group the backend claims is a kernel (SKEIN_FUSE_MEASURE=0): dx + r still the plugin's kernel with its epilogue, the reference's values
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
use Skein\{Add, Cast, Graph, Input, LayerNormGrad};
$S = [4, 64, 256];
$x = new Input('x', DType::BFloat16, $S); $dy = new Input('dy', DType::BFloat16, $S); $r = new Input('r', DType::Float32, $S);
$w = new Input('w', DType::Float32, [256]); $b = new Input('b', DType::Float32, [256]);
$n = new LayerNormGrad(new Cast($dy, DType::Float32), new Cast($x, DType::Float32), $w, $b);
$g = new Graph(['dx' => new Add($n->dx, $r), 'dw' => $n->dweight, 'db' => $n->dbias]);
$in = ['x' => vis_rand($S, 1.0, DType::BFloat16), 'dy' => vis_rand($S, 1.0, DType::BFloat16), 'r' => vis_rand($S), 'w' => vis_rand([256], 1.0, null, 1.0), 'b' => vis_rand([256])];
$want = array_map('vis_flat', (new Skein\Project(backend: 'reference'))->compute($g, $in));
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = array_map('vis_flat', $p->compute($g, $in));
$bad = 0;
foreach ($want as $k => $wv) {
    $scale = max(array_map('abs', $wv)); $worst = 0.0;
    foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
    if ($worst > 1e-4) { $bad++; printf("output %d: %.3g of the largest%s\n", $k, $worst, vis_seed()); }
}
$epi = 0; $gen = 0;
foreach ($p->stats($g)['plans'] as $pl) { $epi += $pl['backend_info']['kernels']['epilogue_adds'] ?? 0; $gen += $pl['backend_info']['gen_kernels'] ?? 0; }
printf("%s, generated kernels %d, the add the plugin kernel's epilogue: %s\n", $bad ? "$bad outputs off" : "the reference's values", $gen, $epi ? 'yes' : 'no');
?>
--EXPECT--
the reference's values, generated kernels 0, the add the plugin kernel's epilogue: yes
