--TEST--
ggml-cuda (compiler 4): a residual block's backward adds the gradient that comes along the residual to layer_norm's input gradient as
layer_norm_grad writes it (a pointwise epilogue of the plugin's kernel, as Inductor fuses the add into its layer_norm backward): no add of
its own. The chess step (512 wide, 256 rows of 128 squares) ran a Float32 add of [32768, 512] per layer norm, 24 a step, 6.1 ms on the
3090, about 400 GB/s
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Add, Cast, Graph, Input, LayerNorm, MatMul, Mul, Project, Sum};
mt_srand(5);
$R = 1000; $D = 192;
$v = ['x' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute(), 'g' => (new Cast(gfd_rand([$D], 0.5), DType::Float32))->compute(),
      'b' => (new Cast(gfd_rand([$D], 0.1), DType::Float32))->compute(), 'w' => (new Cast(gfd_rand([$D, $D], 0.1), DType::Float32))->compute(),
      'r' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute()];
$I = []; foreach ($v as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$f = new MatMul(new LayerNorm($I['x'], $I['g'], $I['b']), $I['w']);
$residual = new Graph(Skein\grad(new Sum(new Mul(new Add($I['x'], $f), $I['r'])), ['x' => $I['x']]));
$plain = new Graph(Skein\grad(new Sum(new Mul($f, $I['r'])), ['x' => $I['x']]));
/* (the nodes that compute: the block with its residual has the same as the one without, the add being layer_norm_grad's epilogue; an
 * add of its own is one more) */
$computing = function (Graph $gr) use ($v) {
    $q = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $out = $q->compute($gr, array_intersect_key($v, $gr->inputs));
    preg_match_all('/"computing_nodes":(\d+)/', json_encode($q->stats($gr)), $m);
    return [array_sum(array_map('intval', $m[1])), array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), $out)];
};
[$nr, $got] = $computing($residual);
[$np] = $computing($plain);
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($residual, $v));
$k = array_key_first($want);
$sc = max(array_map('abs', $want[$k])); $d = 0.0; foreach ($want[$k] as $e => $z) $d = max($d, abs($z - $got[$k][$e]));
echo $nr - $np === 0 ? "the residual's gradient: no node of its own\n" : sprintf("the residual's gradient: %d nodes\n", $nr - $np);
echo $d <= 2e-2 * $sc ? "the input's gradient within autocast's rounding of the reference's\n" : sprintf("gradient %.4g off (scale %.4g)\n", $d, $sc);
?>
--EXPECT--
the residual's gradient: no node of its own
the input's gradient within autocast's rounding of the reference's
