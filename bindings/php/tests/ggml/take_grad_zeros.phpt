--TEST--
ggml-cuda (compiler 4): take()'s gradient (an embedding table's: scatter_add into zeros) sets its result to 0 and adds the rows: the zeros are not made, converted to the table's dtype and back, and copied in (Qwen3-0.6B's BFloat16 table of 151936 x 1024: an arange, a scale, two conversions, a copy and the kernel's own copy of the zeros, 7 ms of a training step; torch's embedding_dense_backward zeroes its result). The updates and the result go into and out of the matrix of rows as reshapes where only dimensions of one element move (no copy each way: 1.5 ms of Qwen3-0.6B's step each); the gradient is the reference's
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, Mul, Project, Sum, Take};
mt_srand(13);
[$V, $D, $N] = [5003, 64, 300];
$ids = [];
for ($i = 0; $i < $N; $i++) $ids[] = $i % 7 === 0 ? 42 : mt_rand(0, $V - 1);   /* (row 42 taken often: rows added together) */
$f32 = fn($t) => (new Cast($t, DType::Float32))->compute();
$in = ['ids' => gfd_ints([$N], $ids), 'r' => $f32(gfd_rand([$N, $D], 1.0))];
$w = new Input('w', DType::Float32, [$V, $D]);
$e = new Take(new Cast($w, DType::BFloat16), new Input('ids', DType::Int64, [$N]), 0);   /* (a BFloat16 model's table) */
$g = new Graph(Skein\grad(new Sum(new Mul(new Cast($e, DType::Float32), new Input('r', DType::Float32, [$N, $D]))), ['dw' => $w]));
$host = fn($v) => gfd_flat($v->buffer->device->hostAccessible ? $v : $v->to(Buffers\CpuDevice::get()));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'require_kernels' => true]);
$got = array_map($host, $p->compute($g, $in));
$bad = [];
foreach ($want as $k => $wv) {
    $sc = max(1e-30, max(array_map('abs', $wv))); $d = 0.0;
    foreach ($wv as $q => $v) $d = max($d, is_nan($got[$k][$q]) ? INF : abs($v - $got[$k][$q]));
    if (!($d <= 1e-2 * $sc)) $bad[] = sprintf('%s %.3g of the largest', $k, $d / $sc);
}
$bi = $p->stats($g)['plans'][0]['backend_info'];
echo $bad ? implode(', ', $bad) : "the reference's gradient", "\n";
/* (before: 20 nodes, 3 copies: an arange and a scale for the zeros, their conversions to BFloat16 and back, their copy into the matrix of rows; then
 * 19 and 2: the updates' and the result's copies. The rounding of the gradient to the table's BFloat16 and back stays, as torch's embedding backward
 * in BFloat16) */
printf("computing nodes %d, copies of views %d\n", $bi['computing_nodes'] ?? -1, $bi['view_copies'] ?? -1);
?>
--EXPECT--
the reference's gradient
computing nodes 17, copies of views 0
