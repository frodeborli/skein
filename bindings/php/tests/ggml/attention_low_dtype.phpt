--TEST--
ggml-cuda (compiler 4, decision): autocast's lower dtype follows the model's weights, libskein's one rule (sk_low_dtype()): a model whose weights are Float16 computes its attention at 'medium' with the Float16 kernels (as torch computes a model loaded in float16), one of Float32 or BFloat16 weights as flash does under BFloat16 autocast. Before, a Float16 model's attention of Float32 activations ran BFloat16: Stable Diffusion's image with a Float16 UNet was 0.089 from diffusers' (regression #19's bound 0.03; 0.015 with the Float16 kernels). The plan's attention counters say which ran; the results are the reference's within each one's bound
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, MatMul, Permute, Project, Reshape};
[$B, $T, $H, $D] = [2, 96, 2, 64];
$ref = new Project(backend: 'reference');
foreach ([DType::Float16, DType::Float32, DType::BFloat16] as $wt) {
    $in = ['x' => vis_rand([$B, $T, $H * $D]), 'w' => (new Cast(vis_rand([$H * $D, $H * $D], 0.1), $wt))->compute()];
    $x = new Input('x', DType::Float32, [$B, $T, $H * $D]);
    $w = new Input('w', $wt, [$H * $D, $H * $D]);
    $heads = fn($e) => new Permute(new Reshape($e, [$B, $T, $H, $D]), [0, 2, 1, 3]);
    $q = new MatMul($x, new Cast($w, DType::Float32));
    $g = new Graph(['y' => new Attention($heads($q), $heads($x), $heads($x))]);
    $want = vis_flat($ref->compute($g, $in)[0]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = vis_flat($p->compute($g, $in)[0]);
    $sc = max(array_map('abs', $want)); $d = 0.0;
    foreach ($want as $e => $v) $d = max($d, abs($v - $got[$e]));
    $b = $s = 0;
    $plan = $p->plan($g);
    array_walk_recursive($plan, function ($v, $k) use (&$b, &$s) { if ($k === 'attn_bf16') $b += $v; if ($k === 'attn_scaled') $s += $v; });
    $kind = $b && !$s ? 'BFloat16' : ($s && !$b ? 'Float16' : "$b BFloat16 and $s Float16");
    printf("%s weights: attention %s, %s\n", $wt->name, $kind, $d <= 7e-3 * $sc ? 'within the reference' : sprintf('%.3g of the largest from the reference', $d / $sc));
}
?>
--EXPECT--
Float16 weights: attention Float16, within the reference
Float32 weights: attention BFloat16, within the reference
BFloat16 weights: attention BFloat16, within the reference
