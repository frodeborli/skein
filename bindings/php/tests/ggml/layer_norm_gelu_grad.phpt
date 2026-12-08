--TEST--
ggml (widen round 13): the gradients of layer_norm (with a weight and a bias) and of gelu (erf and tanh forms) as their own operations, layer_norm_grad and gelu_grad (vision.cu's kernels on ggml-cuda: a pass per row and the column sums; one pass for gelu; ggml's sums and broadcasts elsewhere), equal the reference backend's (the gradients of the decompositions) within 1e-5 of the largest value. The gradient of the decompositions (SKEIN_NO_NORM_GELU_GRAD=1, their reference) was about ten passes each over the activation (ViT-B/16's step: most of its element-wise time); the step's graph has fewer nodes with them
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Gelu, Graph, Input, LayerNorm, Mul, Sum};
use function Skein\grad;

$targets = array_values(array_filter(Skein\backends()['ggml'], fn($d) => in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)));
$ref = new Skein\Project(backend: 'reference');
$x = new Input('x', DType::Float32, [3, 37, 200]); $r = new Input('r', DType::Float32, [3, 37, 200]);
$w = new Input('w', DType::Float32, [200]); $b = new Input('b', DType::Float32, [200]);
$all = ['x' => vis_rand([3, 37, 200], 2.0, null, 0.5), 'r' => vis_rand([3, 37, 200]), 'w' => vis_rand([200], 1.0, null, 1.0), 'b' => vis_rand([200])];
$cases = [
    'layer_norm' => fn() => new Graph(grad(new Sum(new Mul(new LayerNorm($x, $w, $b), $r)), ['x' => $x, 'w' => $w, 'b' => $b])),
    'gelu' => fn() => new Graph(grad(new Sum(new Mul(new Gelu($x), $r)), ['x' => $x])),
    'gelu tanh' => fn() => new Graph(grad(new Sum(new Mul(new Gelu($x, true), $r)), ['x' => $x])),
];
$bad = 0;
foreach ($cases as $name => $make) {
    $g = $make();
    $in = array_intersect_key($all, $g->inputs);
    $want = array_map('vis_flat', $ref->compute($g, $in));
    foreach ($targets as $d) {
        $p = new Skein\Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy');
        $got = array_map('vis_flat', $p->compute($g, $in));
        foreach ($want as $k => $wv) {
            $scale = max(array_map('abs', $wv)); $worst = 0.0;
            foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / $scale);
            if ($worst > 1e-5) { $bad++; printf("%s on %s, gradient %d: %.3g of the largest%s\n", $name, $d, $k, $worst, vis_seed()); }
        }
        $nodes = [$p->plan($g)['plans'][0]['info']['nodes']];
        putenv('SKEIN_NO_NORM_GELU_GRAD=1');
        $g2 = $make();
        $p2 = new Skein\Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy');
        $p2->compute($g2, array_intersect_key($in, $g2->inputs));   /* (the decomposition's gradient reads no bias) */
        $nodes[] = $p2->plan($g2)['plans'][0]['info']['nodes'];
        putenv('SKEIN_NO_NORM_GELU_GRAD');
        if (!($nodes[0] < $nodes[1])) { $bad++; echo "$name on $d: not fewer nodes than the decomposition's gradient: ", json_encode($nodes), "\n"; }
    }
}
echo $bad ? "$bad off\n" : "every gradient within 1e-5, fewer nodes\n";
?>
--EXPECT--
every gradient within 1e-5, fewer nodes
