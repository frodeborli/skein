--TEST--
ggml-cuda (compiler 4): a bias's gradient under autocast (the sum over the rows is of autocast's Float32 set: a Float32 widening of the
BFloat16 gradient goes into it) sums the BFloat16 gradient as it lies, as torch's sum of a BFloat16 tensor: no Float32 copy of it first. The
chess step (512 wide, 256 rows of 128 squares) converted each layer's [32768, 2048] gradient to Float32 for its bias's sum: 479 us of
conversion and a sum over twice the bytes, per layer, on the 3090
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Add, Cast, Gelu, Graph, Input, MatMul, Mul, Project, Sum};
mt_srand(7);
$R = 1024; $D = 256; $F = 512;
$v = ['x' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute(), 'w' => (new Cast(gfd_rand([$D, $F], 0.05), DType::Float32))->compute(),
      'b' => (new Cast(gfd_rand([$F], 0.1), DType::Float32))->compute(), 'w2' => (new Cast(gfd_rand([$F, $D], 0.05), DType::Float32))->compute(),
      'r' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute()];
$I = []; foreach ($v as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$h = new Gelu(new Add(new MatMul($I['x'], $I['w']), $I['b']));
$loss = new Sum(new Mul(new MatMul($h, $I['w2']), $I['r']));
$g = new Graph(Skein\grad($loss, ['b' => $I['b'], 'w' => $I['w']]));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   /* (the default 'medium': autocast) */
$got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), $p->compute($g, $v));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
/* (the nodes that compute: the same step without the bias's gradient asked has one fewer, its column sum; a Float32 copy of the gradient
 * for the sum was a second) */
$computing = function (Graph $gr) use ($v) {
    $q = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $q->compute($gr, array_intersect_key($v, $gr->inputs));
    preg_match_all('/"computing_nodes":(\d+)/', json_encode($q->stats($gr)), $m);
    return array_sum(array_map('intval', $m[1]));
};
$n = $computing($g) - $computing(new Graph(Skein\grad($loss, ['w' => $I['w']])));
$kb = array_key_first($want);   /* (the bias's: the first of the gradients asked) */
$sc = max(array_map('abs', $want[$kb])); $d = 0.0; foreach ($want[$kb] as $e => $z) $d = max($d, abs($z - $got[$kb][$e]));
echo $n === 1 ? "the bias's gradient: one node, its column sum of the BFloat16 gradient\n" : "the bias's gradient: $n nodes\n";
echo $d <= 2e-2 * $sc ? "the bias's gradient within BFloat16's rounding of the reference's\n" : sprintf("bias gradient %.4g off (scale %.4g)\n", $d, $sc);
?>
--EXPECT--
the bias's gradient: one node, its column sum of the BFloat16 gradient
the bias's gradient within BFloat16's rounding of the reference's
