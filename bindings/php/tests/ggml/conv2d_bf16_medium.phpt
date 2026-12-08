--TEST--
ggml-cuda (widen round 13): at matmul precision 'medium' a convolution whose Float32 weight is no captured tensor (a training step's weight, an input of the step) and its gradient compute as the precision's contract says, BFloat16 operands and Float32 sums (autocast's convolutions; the weights stay Float32): the forward, dx and dw equal those of the operands rounded to BFloat16 first and computed at 'highest' (within 1e-5 of the sums of the absolute terms: the order of the Float32 sums). Before, both were Float32 columns and TF32 products (operands rounded to 10 bits, not 7: about 1e-3 off that). Cases: 3 x 3 padded, 1 x 1, strided; the staged columns of whole samples side by side in BFloat16
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Cast, Conv2d, Graph, Input, Maximum, Mul, Neg, Sum};
use function Skein\grad;

$ref = new Skein\Project(backend: 'reference');
$bf = fn($t) => $ref->compute(new Graph(['y' => new Cast(new Cast(new Input('t', DType::Float32, $t->shape->toArray()), DType::BFloat16), DType::Float32)]), ['t' => $t])[0];
$abs = fn($v) => new Maximum($v, new Neg($v));
$bad = 0;
foreach (['3x3 padded' => [[4, 8, 12, 12], [16, 8, 3, 3], 1, 1], '1x1' => [[4, 16, 8, 8], [8, 16, 1, 1], 1, 0], 'stride 2' => [[2, 8, 15, 15], [8, 8, 3, 3], 2, 1]] as $name => [$xs, $ws, $st, $pad]) {
    $ys = (new Conv2d(new Input('x', DType::Float32, $xs), vis_rand($ws), null, $st, $pad))->shape->toArray();
    $in = ['x' => vis_rand($xs), 'w' => vis_rand($ws, 0.5), 'r' => vis_rand($ys)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $make = fn($x, $w, $r) => ['y' => new Conv2d($x, $w, null, $st, $pad)] + grad(new Sum(new Mul(new Conv2d($x, $w, null, $st, $pad), $r)), ['x' => $x, 'w' => $w]);
    $g = new Graph($make($I['x'], $I['w'], $I['r']));
    $S = array_map('vis_flat', $ref->compute(new Graph($make($abs($I['x']), $abs($I['w']), $abs($I['r']))), $in));
    $rounded = array_map($bf, $in);
    $want = array_map('vis_flat', (new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'highest'))->compute($g, $rounded));
    $got = array_map('vis_flat', (new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium'))->compute($g, $in));
    foreach ($want as $k => $wv) {
        $worst = 0.0;
        foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / max(abs($S[$k][$i]), 1e-30));
        if ($worst > 1e-5) { $bad++; printf("%s, %s: %.3g of the absolute sum off the BFloat16 operands' result%s\n", $name, ['y', 'dx', 'dw'][$k], $worst, vis_seed()); }
    }
}
echo $bad ? "$bad off\n" : "the forward and both gradients at 'medium': BFloat16 operands, Float32 sums\n";
?>
--EXPECT--
the forward and both gradients at 'medium': BFloat16 operands, Float32 sums
