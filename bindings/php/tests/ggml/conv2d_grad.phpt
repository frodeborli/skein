--TEST--
ggml (widen round 11): conv2d's gradients as conv2d_grad (dx = col2im(w^T dy), dw = dy im2col(x)^T: vision.cu's kernels on ggml-cuda, ggml's
im2col, products and IM2COL_BACK on ggml-cpu) equal the reference backend's (the gradient of conv2d's decomposition, Float32 at 'highest')
within matmul's contract (relative to the sums of the absolute terms), on vision.inc's cases: strides, padding, dilation, odd sizes, 1x1, a
kernel as large as the padded input; and the bias's gradient. The gradient of the decomposition (SKEIN_NO_CONV2D_GRAD=1, its reference) was
KH KW strided slices and as many scatters into zeros per convolution: ResNet-50's step spent most of its time in those copies. The step's
graph has fewer nodes with it
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Conv2d, Graph, Input, Maximum, Mul, Neg, Sum};
use function Skein\grad;

$targets = [];
foreach (Skein\backends()['ggml'] as $d) if (in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)) $targets[$d] = ['device' => $d];
if (isset($targets['ggml-cuda:0'])) $targets['ggml-cuda:0 conv2d_grad_kernel=off'] = ['device' => 'ggml-cuda:0', 'conv2d_grad_kernel' => 'off'];
$ref = new Skein\Project(backend: 'reference');
$abs = fn($v) => new Maximum($v, new Neg($v));
$bad = $n = 0;
foreach (vis_conv_cases() as $name => [$xs, $ws, $b, $st, $pad, $dil]) {
    $ys = (new Conv2d(new Input('x', DType::Float32, $xs), vis_rand($ws), null, $st, $pad, $dil))->shape->toArray();
    $in = ['x' => vis_rand($xs), 'w' => vis_rand($ws, 0.5), 'b' => vis_rand([$ws[0]]), 'r' => vis_rand($ys)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $loss = fn($x, $w, $r) => new Sum(new Mul(new Conv2d($x, $w, $b ? $I['b'] : null, $st, $pad, $dil), $r));
    $wrt = ['x' => $I['x'], 'w' => $I['w']] + ($b ? ['b' => $I['b']] : []);
    $g = new Graph(grad($loss($I['x'], $I['w'], $I['r']), $wrt));
    $sg = new Graph(grad($loss($abs($I['x']), $abs($I['w']), $abs($I['r'])), $wrt));   /* (the sums of the absolute terms: the contract's scale) */
    unset($in['b']);   /* (no gradient reads the bias) */
    $want = array_map('vis_flat', $ref->compute($g, $in));
    $S = array_map('vis_flat', $ref->compute($sg, $in));
    foreach ($targets as $label => $opts) foreach (['highest' => 0, 'high' => 0, 'medium' => 0] as $prec => $tol) {
        $tol = matmul_bound($prec, 0, $prec === 'medium' && !str_starts_with($label, 'ggml-cpu') ? DType::BFloat16 : null) + 2e-6;
        /* (compiler round 4: at 'medium' a training step on a GPU is autocast (on the CPU it is not, as torch's), the gradients BFloat16 results: one rounding more, as torch's: its dw of "one pixel" at seed 1209082369 is 0.0086398 S on the 3090, ours 0.00864, the operands' bound 0.0078278) */
        /* (matmul's contract, matmul_bound.inc; the sums' order: 2e-6. 'high' (widen round 13): no operand rounded below TF32) */
        $n++;
        $got = array_map('vis_flat', (new Skein\Project(backend: 'ggml', options: $opts, matmulPrecision: $prec))->compute($g, $in));
        foreach ($want as $k => $wv) {
            $worst = 0.0;
            foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / max(abs($S[$k][$i]), 1e-30));
            if ($worst > $tol) { $bad++; printf("%s, %s at %s on %s: %.3g of the absolute sum (tolerance %g)%s\n", $name, ['dx', 'dw', 'db'][$k], $prec, $label, $worst, $tol, vis_seed()); }
        }
    }
}
echo $bad ? "$bad of $n out of the contract\n" : "every conv2d gradient within the contract\n";
/* the graph: conv2d_grad against the gradient of the decomposition */
foreach (array_keys(array_filter($targets, fn($k) => !str_contains($k, '='), ARRAY_FILTER_USE_KEY)) as $d) {
    $nodes = [];
    foreach ([false, true] as $off) {
        putenv($off ? 'SKEIN_NO_CONV2D_GRAD=1' : 'SKEIN_NO_CONV2D_GRAD');
        $x = new Input('x', DType::Float32, [2, 8, 16, 16]);
        $c = new Conv2d($x, vis_rand([16, 8, 3, 3]), null, 2, 1);
        $g = new Graph(grad(new Sum(new Mul($c, $c)), ['x' => $x]));
        $p = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
        $p->compute($g, ['x' => vis_rand([2, 8, 16, 16])]);
        $nodes[] = $p->plan($g)['plans'][0]['info']['nodes'];
    }
    putenv('SKEIN_NO_CONV2D_GRAD');
    echo "$d: fewer nodes than the decomposition's gradient: ", var_export($nodes[0] * 4 < $nodes[1], true), "\n";
}
?>
--EXPECTREGEX--
every conv2d gradient within the contract
(ggml-c(uda|pu):0: fewer nodes than the decomposition's gradient: true\n?)+
