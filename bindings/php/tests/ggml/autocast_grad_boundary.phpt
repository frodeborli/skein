--TEST--
ggml-cuda (compiler round 4): a gradient read outside the backward pass (the update's clip norm, an output) is read in its dtype as written, as
torch's .grad of a Float32 parameter: Float32, rounded once from the BFloat16 product. A gradient of 1 + 2^-7 in every element (exact in
BFloat16): its square is 1 + 2^-6 + 2^-14 in Float32 (clip_grad_norm_'s), 1 + 2^-6 as a BFloat16 product; the clipped gradient 0.75 g is
0.755859375 in Float32, 0.7578125 in BFloat16. Before, autocast dropped the optimizer's Cast(g, Float32) as an identity as written: the chess
step's clip norm squared its gradients in BFloat16
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Mul, Project, Sum};
$f = fn(array $a, array $shape) => Buffer::fromString(pack('g*', ...$a))->view(DType::Float32, $shape);
$x = $f(array_merge(array_fill(0, 4, 1.0), array_fill(0, 4, 2 ** -7), array_fill(0, 8, 0.0)), [4, 4]);   // (each column sums to 1 + 2^-7)
$v = ['x' => $x, 'w' => $f(array_fill(0, 16, 0.5), [4, 4]), 'c' => $f([0.75], [])];
$I = ['x' => new Input('x', DType::Float32, [4, 4]), 'w' => new Input('w', DType::Float32, [4, 4]), 'c' => new Input('c', DType::Float32, [])];
$gw = Skein\grad(new Sum(new MatMul($I['x'], $I['w'])), ['w' => $I['w']])['w'];   // (x^T times ones: 1 + 2^-7 everywhere)
$w32 = new Cast($gw, DType::Float32);
$g = new Graph(['g' => $gw, 'sq' => new Sum(new Mul($w32, $w32)), 'clipped' => new Mul($gw, new Cast($I['c'], $gw->dtype)),
    'p' => new MatMul($gw, $I['x'])]);   // (a product reads the gradient too, as AdamW's update reads it in a training step: autocast keeps it in BFloat16, not widened for its Float32 readers)
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   /* (the default 'medium': autocast) */
$o = $p->compute($g, array_intersect_key($v, $g->inputs));   // (the gradient does not read w)
$host = fn($t) => unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString());
[$og, $os, $oc] = array_values($o);   // (in the graph's order)
$gv = $host($og); $sq = $host($os)[1]; $cl = $host($oc);
echo "the gradient: ", count(array_unique($gv)) === 1 && $gv[1] === 1 + 2 ** -7 ? "1 + 2^-7" : "NO (" . implode(' ', array_unique($gv)) . ")", "\n";
echo "the sum of squares: ", $sq === 16 * (1 + 2 ** -6 + 2 ** -14) ? "Float32's" : sprintf("NO (%.10g)", $sq), "\n";
echo "the clipped gradient: ", count(array_unique($cl)) === 1 && $cl[1] === 0.755859375 ? "Float32's" : "NO (" . implode(' ', array_unique($cl)) . ")", "\n";
?>
--EXPECT--
the gradient: 1 + 2^-7
the sum of squares: Float32's
the clipped gradient: Float32's
