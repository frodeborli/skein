--TEST--
ggml-cpu (compiler 4): the dtype the backend computes a step in is declared on the CPU too (sk_backend.compute_dtypes), and libskein makes the conversions steps of the graph there, with no fusion to take them: the graph states what is computed. ggml's element-wise operations compute BFloat16 in Float32; here silu, mul and add of BFloat16 values, read by products: no conversion made by the translation for them (backend_info lowering_conversions_by; the products' own, which read their BFloat16 operands in Float32 on the CPU, are left: not declared yet); the reference's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Graph, Input, MatMul, Silu};
$dt = DType::BFloat16;
$x = new Input('x', $dt, [64, 128]); $w1 = new Input('w1', $dt, [128, 96]); $w2 = new Input('w2', $dt, [128, 96]);
$s = new Silu(new MatMul($x, $w1));
$g = new Graph(['h' => ($s * new MatMul($x, $w2)) + $s, 's' => $s]);
$in = ['x' => vis_rand([64, 128], 1.0, $dt), 'w1' => vis_rand([128, 96], 0.06, $dt), 'w2' => vis_rand([128, 96], 0.06, $dt)];
$want = vis_flat((new Skein\Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
$got = vis_flat($p->compute($g, $in)[0]);
$scale = max(array_map('abs', $want)); $worst = 0.0;
foreach ($want as $i => $v) $worst = max($worst, abs($got[$i] - $v) / $scale);
$by = null;
foreach ($p->stats($g)['plans'] as $pl) if (isset($pl['backend_info']['lowering_conversions_by'])) { $by ??= []; foreach ($pl['backend_info']['lowering_conversions_by'] as $op => $k) $by[$op] = ($by[$op] ?? 0) + $k; }
printf("%s, conversions made by the translation: %s\n", $worst <= 2e-2 ? "the reference's values" : sprintf('%.3g of the largest off%s', $worst, vis_seed()), $by === null ? 'not said' : ($by ? json_encode($by) : 'none'));
--EXPECT--
the reference's values, conversions made by the translation: {"matmul":6}
