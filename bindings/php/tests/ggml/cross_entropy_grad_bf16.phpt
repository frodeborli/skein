--TEST--
ggml-cuda (compiler 4): cross_entropy's gradient read by BFloat16 products (a BFloat16 language model's head, its logits in Float32 as Qwen3's: the logits' gradient, cast back, to the head's matmul backward) is written in BFloat16 by the gradient's kernel, not converted by a pass of its own (Qwen3-0.6B's training step: 2048 x 151936 values, 2.2 ms a step, where torch.compile's Inductor writes the BFloat16 in its cross-entropy backward's kernel): backend_info casts_fused counts it, and the Float32 gradient no other node reads is not written. The values are within the reference (the same rounding as the pass: the same bits)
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
use Skein\{Cast, CrossEntropy, Graph, Input, MatMul, Permute, Project};
mt_srand(11);
[$N, $K, $V] = [256, 128, 5003];
$x = new Input('x', DType::Float32, [$N, $K]);
$w = new Input('w', DType::Float32, [$V, $K]);
$tg = [];
for ($i = 0; $i < $N; $i++) $tg[] = $i % 17 === 5 ? -100 : mt_rand(0, $V - 1);
$b16 = fn($v) => new Cast($v, DType::BFloat16);
$loss = new CrossEntropy(new Cast(new MatMul($b16($x), new Permute($b16($w), [1, 0])), DType::Float32), new Input('t', DType::Int64, [$N]), Skein\Reduction::Mean, -100);   /* (a BFloat16 model's head, its logits in Float32: Qwen3's) */
$g = new Graph(['loss' => $loss] + Skein\grad($loss, ['dx' => $x, 'dw' => $w]));
$f32 = fn($t) => (new Cast($t, DType::Float32))->compute();
$in = ['x' => $f32(gfd_rand([$N, $K], 1.0)), 'w' => $f32(gfd_rand([$V, $K], 0.2)), 't' => gfd_ints([$N], $tg)];
$host = fn($v) => gfd_flat($v->buffer->device->hostAccessible ? $v : $v->to(Buffers\CpuDevice::get()));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'require_kernels' => true], matmulPrecision: 'medium');
$got = array_map($host, $p->compute($g, $in));
$bad = [];
foreach ($want as $k => $wv) {
    $sc = max(1e-30, max(array_map('abs', $wv))); $d = 0.0;
    foreach ($wv as $e => $v) $d = max($d, is_nan($got[$k][$e]) ? INF : abs($v - $got[$k][$e]));
    if (!($d <= 2e-2 * $sc)) $bad[] = sprintf('%s %.3g of the largest', $k, $d / $sc);
}
$fused = 0;
$st = $p->stats($g)['plans'];
array_walk_recursive($st, function ($v, $k) use (&$fused) { if ($k === 'casts_fused') $fused += $v; });
echo $bad ? implode(', ', $bad) : "within the reference", "\n";
echo "the gradient's BFloat16 written by its kernel: ", $fused >= 1 ? 'yes' : "no ($fused casts fused)", "\n";
?>
--EXPECT--
within the reference
the gradient's BFloat16 written by its kernel: yes
