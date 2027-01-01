--TEST--
ggml-cuda (compiler 4): a product's BFloat16 copy of a value costs no pass of its own: it is written by a node that passes over the value anyway. The column sum of the same value (a bias's gradient: the gradient that is summed is also cast for the products), or the layer_norm that makes it and that only products read. Either mechanism satisfies this: the plugin's node writing the copy (casts_fused), or a generated kernel of the producer and the cast (libskein's fusion, once the copy is a cast step: compute dtypes). What is checked is that no conversion runs as a node of its own over the value (backend_info conversion_nodes: only the copy of the product's other operand, an input nothing else passes over), and the reference backend's results within BFloat16's products. Before, each copy was a cast of its own (vis_to_bf16): 100 of a chess encoder's 150 casts a training step
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Graph, Input, LayerNorm, MatMul, Mul, Sum};

$x = new Input('x', DType::Float32, [256, 192]); $w = new Input('w', DType::Float32, [192, 128]);
$g1 = new Input('g', DType::Float32, [192]); $b1 = new Input('b', DType::Float32, [192]);
$all = ['x' => vis_rand([256, 192], 2.0, null, 0.3), 'w' => vis_rand([192, 128], 0.2), 'g' => vis_rand([192], 1.0, null, 1.0), 'b' => vis_rand([192])];
$h = new Mul($x, 2.0);   // (a computed value: summed over its rows and read by a product)
$cases = [
    'a column sum and a product of one value' => new Graph(['sum' => new Sum($h, [0]), 'y' => new MatMul($h, $w)]),
    'a layer_norm read by a product only' => new Graph(['y' => new MatMul(new LayerNorm($x, $g1, $b1), $w)]),
];
$ref = new Skein\Project(backend: 'reference');
foreach ($cases as $name => $g) {
    $in = array_intersect_key($all, $g->inputs);
    $want = array_map('vis_flat', $ref->compute($g, $in));
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = array_map('vis_flat', $p->compute($g, $in));
    $worst = 0.0;
    foreach ($want as $k => $wv) {
        $scale = max(array_map('abs', $wv));
        foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
    }
    $conv = 0;
    foreach ($p->stats($g)['plans'] as $pl) $conv += $pl['backend_info']['conversion_nodes'] ?? 99;
    printf("%s: %s, conversions run as nodes of their own: %d\n", $name, $worst <= 1e-2 ? "the reference's values" : sprintf('DIFFERENT (%.3g of the largest%s)', $worst, vis_seed()), $conv);
}
?>
--EXPECT--
a column sum and a product of one value: the reference's values, conversions run as nodes of their own: 1
a layer_norm read by a product only: the reference's values, conversions run as nodes of their own: 1
