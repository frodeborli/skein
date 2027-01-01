--TEST--
ggml-cuda (compiler 4): one value read by two products through two reshapes of it, at 'medium' (libskein's compute-dtypes pass writes each product's BFloat16 copy as a cast of its operand: a cast of each reshape), is converted once, in the kernel that makes it: the pass casts the bytes the reshapes read and takes each reshape of the copy (one generated kernel, h's multiplication and its cast; conversions run as nodes of their own: 1). As two conversions, chess's step converted the policy gradient (4168 x 8192) twice, once for dx's product and once for dW's. The values are the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Graph, Input, MatMul, Mul, Project, Reshape, Softmax};
[$B, $T, $C, $N, $M] = [4, 128, 256, 256, 256];
$x = new Input('x', DType::Float32, [$B, $T, $C]); $w = new Input('w', DType::Float32, [$C, $N]); $u = new Input('u', DType::Float32, [$C / 2, $M]);
$h = new Mul($x, 2.0);   // (a value a node makes)
$g = new Graph([
    'a' => new MatMul(new Reshape($h, [$B * $T, $C]), $w),
    'b' => new MatMul(new Reshape($h, [$B * $T * 2, $C / 2]), $u),
    'c' => new Softmax($w, -1),   // (a named operation: the graph goes through the backend's passes, the compute-dtypes pass and fusion)
]);
$in = ['x' => vis_rand([$B, $T, $C], 1.0), 'w' => vis_rand([$C, $N], 0.5), 'u' => vis_rand([$C / 2, $M], 0.5)];
$want = array_map('vis_flat', (new Project(backend: 'reference'))->compute($g, $in));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
$got = array_map('vis_flat', $p->compute($g, $in));
$bad = [];
foreach ($want as $k => $wv) {
    $sc = max(array_map('abs', $wv)); $d = 0.0;
    foreach ($wv as $e => $v) $d = max($d, abs($v - $got[$k][$e]));
    if ($d > 1e-2 * $sc) $bad[] = sprintf('%s %.3g of the largest', $k, $d / $sc);
}
$conv = 0; $gen = 0;
foreach ($p->stats($g)['plans'] as $pl) { $conv += $pl['backend_info']['conversion_nodes'] ?? 99; $gen += $pl['backend_info']['gen_kernels'] ?? 0; }
echo $bad ? 'DIFFERENT: ' . implode(', ', $bad) : "the reference's values", ", generated kernels: $gen, conversions run as nodes of their own: $conv\n";
?>
--EXPECT--
the reference's values, generated kernels: 1, conversions run as nodes of their own: 1
