--TEST--
ggml-cuda (compiler 4): a GELU MLP's bias gradient under autocast sums gelu_grad's result in the pass that makes it (Inductor's fused
GeluBackward + sum): one pass over the [rows, 4 d] gradient and one launch less a layer, the same values (the column sum computes the value as
vis_gelu_grad does, writes it for the products that read it, and sums what it wrote). Before, gelu_grad wrote the value and the column sum read
it again
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Add, Cast, Gelu, Graph, Input, MatMul, Mul, Project, Sum};
mt_srand(11);
$R = 1024; $D = 128; $F = 512;
$v = ['x' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute(), 'w' => (new Cast(gfd_rand([$D, $F], 0.05), DType::Float32))->compute(),
      'b' => (new Cast(gfd_rand([$F], 0.1), DType::Float32))->compute(), 'w2' => (new Cast(gfd_rand([$F, $D], 0.05), DType::Float32))->compute(),
      'r' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute()];
$I = []; foreach ($v as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
foreach (['erf' => false, 'tanh' => true] as $form => $approx) {
    $h = new Gelu(new Add(new MatMul($I['x'], $I['w']), $I['b']), approximate: $approx);
    $g = new Graph(Skein\grad(new Sum(new Mul(new MatMul($h, $I['w2']), $I['r'])), ['b' => $I['b'], 'w' => $I['w'], 'x' => $I['x']]));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   /* (the default 'medium': autocast) */
    $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), $p->compute($g, $v));
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    preg_match_all('/"gelu_colsums":(\d+)/', json_encode($p->stats($g)), $m);
    $n = array_sum(array_map('intval', $m[1]));
    $off = [];
    foreach ($want as $k => $wv) { $sc = max(array_map('abs', $wv)); $d = 0.0; foreach ($wv as $e => $z) $d = max($d, abs($z - $got[$k][$e])); if ($d > 2e-2 * $sc) $off[] = sprintf('%s %.3g of %.3g', $k, $d, $sc); }
    echo "$form: ", $n === 1 ? "gelu_grad in the bias gradient's sum" : "gelu_grad passes in a sum: $n", ", ", $off ? 'off: ' . implode(', ', $off) : "the gradients within BFloat16's rounding of the reference's", "\n";
}
?>
--EXPECT--
erf: gelu_grad in the bias gradient's sum, the gradients within BFloat16's rounding of the reference's
tanh: gelu_grad in the bias gradient's sum, the gradients within BFloat16's rounding of the reference's
