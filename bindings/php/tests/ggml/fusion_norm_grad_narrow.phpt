--TEST--
ggml-cuda (compiler 4): a generated kernel that takes a norm gradient's dx where the operation stays for its weight's gradient does not write the Float32 widenings of dy and x that only dw reads: the operation kept reads the BFloat16 values as they are (the backend widens them for itself), as torch's weight gradient reads them. As results the kernel wrote both, 16 MB of a [2048, 1024] norm. Here rms_norm_grad of widened BFloat16 operands, dx + r narrowed and dw read: the kernel's one result, the reference's values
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
use Skein\{Add, Cast, Graph, Input, RmsNormGrad};
$S = [4, 64, 256];
$x = new Input('x', DType::BFloat16, $S); $dy = new Input('dy', DType::BFloat16, $S); $r = new Input('r', DType::Float32, $S); $w = new Input('w', DType::Float32, [256]);
$n = new RmsNormGrad(new Cast($dy, DType::Float32), new Cast($x, DType::Float32), $w);
$g = new Graph(['dx' => new Cast(new Add($n->dx, $r), DType::BFloat16), 'dw' => $n->dw]);
$in = ['x' => vis_rand($S, 1.0, DType::BFloat16), 'dy' => vis_rand($S, 1.0, DType::BFloat16), 'r' => vis_rand($S), 'w' => vis_rand([256], 1.0, null, 1.0)];
$want = array_map('vis_flat', (new Skein\Project(backend: 'reference'))->compute($g, $in));
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = array_map('vis_flat', $p->compute($g, $in));
$bad = 0;
foreach ($want as $k => $wv) {
    $scale = max(array_map('abs', $wv)); $worst = 0.0;
    foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
    if ($worst > 1e-2) { $bad++; printf("output %d: %.3g of the largest%s\n", $k, $worst, vis_seed()); }   /* (BFloat16: 2^-8) */
}
$info = $p->plan($g)['plans'][0]['info'];
printf("%s, %d generated kernel%s, %s\n", $bad ? "$bad outputs off" : "the reference's values", $info['gen_kernels'], $info['gen_kernels'] == 1 ? '' : 's',
    $info['gen_result_nodes'] === 0 ? 'its one result' : "{$info['gen_result_nodes']} results");
?>
--EXPECT--
the reference's values, 1 generated kernel, its one result
