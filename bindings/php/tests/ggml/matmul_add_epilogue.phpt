--TEST--
ggml-cuda (compiler 4): the add that reads a product and that nothing else reads is the product's epilogue (cuBLASLt's, as PyTorch's addmm): a bias added to each row, or a value of the product's size added. The results are the reference backend's within the products' precision ('medium': BFloat16 operands, 'high': TF32). Before, the add was a pass of its own over the product's result: 13 of a chess encoder's training step (each layer's qkv bias)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Add, Graph, Input, MatMul, Mul};

$x = new Input('x', DType::Float32, [4, 64, 192]); $w = new Input('w', DType::Float32, [192, 128]);
$b = new Input('b', DType::Float32, [128]); $r = new Input('r', DType::Float32, [4, 64, 128]);
$all = ['x' => vis_rand([4, 64, 192], 2.0, null, 0.3), 'w' => vis_rand([192, 128], 0.2), 'b' => vis_rand([128], 1.0, null, 0.5), 'r' => vis_rand([4, 64, 128])];
$h = new Mul($x, 2.0);   // (a computed value: its products are the plugin's own)
$cases = [
    'a bias' => new Graph(['y' => new Add(new MatMul($h, $w), $b)]),
    'a value of the product\'s size' => new Graph(['y' => new Add($r, new MatMul($h, $w))]),
    'a product read by another node too (not fused)' => new Graph(['y' => new Add(($m = new MatMul($h, $w)), $b), 'm' => $m]),
];
$ref = new Skein\Project(backend: 'reference');
foreach (['medium' => 1e-2, 'high' => 2e-3] as $prec => $tol) foreach ($cases as $name => $g) {
    $in = array_intersect_key($all, $g->inputs);
    $want = array_map('vis_flat', $ref->compute($g, $in));
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: $prec);
    $got = array_map('vis_flat', $p->compute($g, $in));
    $worst = 0.0;
    foreach ($want as $k => $wv) {
        $scale = max(array_map('abs', $wv));
        foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
    }
    $fused = 0;
    $plan = $p->plan($g);
    array_walk_recursive($plan, function ($v, $k) use (&$fused) { if ($k === 'matmul_adds') $fused += $v; });
    printf("%s, %s: %s, adds in the product %d\n", $prec, $name, $worst <= $tol ? "the reference's values" : sprintf('DIFFERENT (%.3g of the largest%s)', $worst, vis_seed()), $fused);
}
?>
--EXPECT--
medium, a bias: the reference's values, adds in the product 1
medium, a value of the product's size: the reference's values, adds in the product 1
medium, a product read by another node too (not fused): the reference's values, adds in the product 0
high, a bias: the reference's values, adds in the product 1
high, a value of the product's size: the reference's values, adds in the product 1
high, a product read by another node too (not fused): the reference's values, adds in the product 0
