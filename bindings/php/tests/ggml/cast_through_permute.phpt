--TEST--
ggml-cuda (compiler 4): a cast of a permuted value is the permute of the cast (build()'s rule: the same elements moved the same way). A product reading cast(permute(h)), as a weight's gradient reads an activation transposed, reads the BFloat16 copy of h as a view: no transposed Float32 copy of h is laid out first (backend_info view_copies 0), and the values are the reference backend's. Before, the Float32 value was copied transposed and then converted (chess's step under the compute-dtypes pass: 4 transposing copies and 5 conversions more a step)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, MatMul, Mul, Permute};
$x = new Input('x', DType::Float32, [512, 256]); $dy = new Input('dy', DType::Float32, [512, 128]);
$h = new Mul($x, 2.0);   // (a computed value: an input is read where it is)
$g = new Graph(['dw' => new MatMul(new Cast(new Permute($h, [1, 0]), DType::BFloat16), new Cast($dy, DType::BFloat16))]);
$in = ['x' => vis_rand([512, 256], 1.0), 'dy' => vis_rand([512, 128], 0.5)];
$want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = vis_flat($p->compute($g, $in)[0]);
$scale = max(array_map('abs', $want)); $worst = 0.0;
foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
$vc = 0;
foreach ($p->stats($g)['plans'] as $pl) $vc += $pl['backend_info']['view_copies'] ?? 99;
printf("%s, copies laying out a view: %d\n", $worst <= 1e-2 ? "the reference's values" : sprintf('DIFFERENT (%.3g of the largest%s)', $worst, vis_seed()), $vc);
?>
--EXPECT--
the reference's values, copies laying out a view: 0
