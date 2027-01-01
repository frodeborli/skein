--TEST--
ggml-cuda (compiler 4): a GLU, silu of one product times another of the same activation, is kept from fusion only where the backend computes it inside its products' kernel (ggml-cuda's one-row products: sk_backend.own_steps). A rule of the fusion pass kept every such pair, where a training step's products are the plugin's own and nothing fused them: Qwen3's MLP ran as silu and mul with five conversions around them, in each of 28 layers. Here the GLU of 512 rows, its silu also read elsewhere, in BFloat16 and Float32: a generated kernel; of one row, read once: ggml's, no generated kernel; the reference's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Graph, Input, MatMul, Silu};
foreach ([['512 rows, BFloat16, silu read twice', 512, DType::BFloat16, true], ['512 rows, Float32, silu read twice', 512, DType::Float32, true], ['one row, Float32', 1, DType::Float32, false]] as [$what, $rows, $dt, $twice]) {
    $x = new Input('x', $dt, [$rows, 256]); $w1 = new Input('w1', $dt, [256, 512]); $w2 = new Input('w2', $dt, [256, 512]);
    $s = new Silu(new MatMul($x, $w1));
    $h = $s * new MatMul($x, $w2);
    $g = new Graph($twice ? ['h' => $h, 's' => $s] : ['h' => $h]);
    $in = ['x' => vis_rand([$rows, 256], 1.0, $dt), 'w1' => vis_rand([256, 512], 0.06, $dt), 'w2' => vis_rand([256, 512], 0.06, $dt)];
    $want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = vis_flat($p->compute($g, $in)[0]);
    $scale = max(array_map('abs', $want)); $worst = 0.0;
    foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
    $gen = 0;
    foreach ($p->stats($g)['plans'] as $pl) $gen += $pl['backend_info']['gen_kernels'] ?? 0;
    /* (the products at the default precision, medium: BFloat16 operands for Float32 ones too) */
    printf("%s: %s, generated kernels %s\n", $what, $worst <= 2e-2 ? "the reference's values" : sprintf('%.3g of the largest off%s', $worst, vis_seed()), $gen ? 'some' : 'none');
}
?>
--EXPECT--
512 rows, BFloat16, silu read twice: the reference's values, generated kernels some
512 rows, Float32, silu read twice: the reference's values, generated kernels some
one row, Float32: the reference's values, generated kernels none
