--TEST--
ggml-cuda (compiler 4): the dtype the backend computes a step in is declared to libskein (sk_backend.compute_dtypes), which makes the conversions steps of the graph before fusion: ggml's element-wise operations compute BFloat16 in Float32, and the translation widened each operand and rounded each result where fusion did not see it (about 360 of the 513 conversions of Qwen3-0.6B's BFloat16 training step). Here silu, mul and add of BFloat16 values, read by products: a generated kernel over them and their conversions, and none made by the translation (backend_info lowering_conversions); the reference's values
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
$dt = DType::BFloat16;
$x = new Input('x', $dt, [512, 256]); $w1 = new Input('w1', $dt, [256, 512]); $w2 = new Input('w2', $dt, [256, 512]);
$s = new Silu(new MatMul($x, $w1));
$h = ($s * new MatMul($x, $w2)) + $s;
$g = new Graph(['h' => $h, 's' => $s]);
$in = ['x' => vis_rand([512, 256], 1.0, $dt), 'w1' => vis_rand([256, 512], 0.06, $dt), 'w2' => vis_rand([256, 512], 0.06, $dt)];
$want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$got = vis_flat($p->compute($g, $in)[0]);
$scale = max(array_map('abs', $want)); $worst = 0.0;
foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
$gen = 0; $conv = null;
foreach ($p->stats($g)['plans'] as $pl) { $gen += $pl['backend_info']['gen_kernels'] ?? 0; if (isset($pl['backend_info']['lowering_conversions'])) $conv = ($conv ?? 0) + $pl['backend_info']['lowering_conversions']; }
printf("%s, generated kernels %s, conversions made by the translation: %s\n", $worst <= 2e-2 ? "the reference's values" : sprintf('%.3g of the largest off%s', $worst, vis_seed()), $gen ? 'some' : 'none', $conv === null ? 'not said' : $conv);
/* (the count is of every conversion the translation makes for a step's values, by the step's operation. A Float32 product at matmul
 * precision 'medium' (a silu of it) reads BFloat16 copies of both operands: declared (compiler 4), libskein writes the casts and a product of the copies
 * with a Float32 result (matmul's iv[1]); before, the product's translation made them, own_matmul()'s to16: {"matmul":2}) */
$a = new Input('a', DType::Float32, [512, 256]); $b = new Input('b', DType::Float32, [256, 512]);
$g = new Graph(['c' => new Silu(new MatMul($a, $b))]);   /* (a named operation after it: libskein lowers a bound of primitives only as it is, graph.cpp prog_for()) */
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$p->compute($g, ['a' => vis_rand([512, 256], 1.0, DType::Float32), 'b' => vis_rand([256, 512], 0.06, DType::Float32)]);
$by = null;
foreach ($p->stats($g)['plans'] as $pl) if (isset($pl['backend_info']['lowering_conversions_by'])) { $by ??= []; foreach ($pl['backend_info']['lowering_conversions_by'] as $op => $k) $by[$op] = ($by[$op] ?? 0) + $k; }
$d = 0.0; $want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $ab = ['a' => vis_rand([512, 256], 1.0, DType::Float32), 'b' => vis_rand([256, 512], 0.06, DType::Float32)])[0]);
$got = vis_flat($p->compute($g, $ab)[0]); $sc = max(array_map('abs', $want));
foreach ($want as $k => $v) $d = max($d, abs($got[$k] - $v) / $sc);
echo "a Float32 product: conversions made by the translation: ", $by === null ? 'not said' : ($by ? json_encode($by) : 'none'), ", ", $d <= 2e-2 ? "the reference's values" : sprintf('%.3g of the largest off', $d), "\n";
--EXPECT--
the reference's values, generated kernels some, conversions made by the translation: 0
a Float32 product: conversions made by the translation: none, the reference's values
