--TEST--
ggml (widen round 11): batch_norm (the batch's statistics per channel; results y, the mean and the biased variance) and its gradient
batch_norm_grad (dx, dweight, dbias) equal the reference backend's (their decompositions) on vision.cu's kernels (ggml-cuda), ggml's sums
and broadcasts (batch_norm_kernel=off, ggml-cpu): 4-d and 2-d inputs, odd sizes, a few values per channel, values far from 0 (the
variance from the mean, two passes). skein-std's batch norm was its decomposition: about ten passes over the activation forward and more
backward (ResNet-50: about 120 ms of a 460 ms step). The step's graph has fewer nodes with them
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{BatchNorm, Graph, Input, Mul, Sum};
use function Skein\grad;

$targets = [];
foreach (Skein\backends()['ggml'] as $d) if (in_array($d, ['ggml-cuda:0', 'ggml-cpu:0'], true)) $targets[$d] = ['device' => $d];
if (isset($targets['ggml-cuda:0'])) $targets['ggml-cuda:0 batch_norm_kernel=off'] = ['device' => 'ggml-cuda:0', 'batch_norm_kernel' => 'off'];
$ref = new Skein\Project(backend: 'reference');
$bad = $n = 0;
foreach (['[4, 8, 5, 7]' => [[4, 8, 5, 7], 1.0, 0.0], '[2, 3, 1, 3]' => [[2, 3, 1, 3], 1.0, 0.0], '[16, 5] (2-d)' => [[16, 5], 1.0, 0.0],
          '[3, 6, 9, 11], values about 100' => [[3, 6, 9, 11], 1.0, 100.0], '[8, 64, 14, 14]' => [[8, 64, 14, 14], 2.0, 0.5]] as $name => [$xs, $sc, $off]) {
    $C = $xs[1];
    $in = ['x' => vis_rand($xs, $sc, null, $off), 'w' => vis_rand([$C], 1.0, null, 1.0), 'b' => vis_rand([$C]), 'r' => vis_rand($xs)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $bn = new BatchNorm($I['x'], $I['w'], $I['b'], 1e-5);
    $g = new Graph(['y' => $bn, 'mean' => $bn->mean, 'var' => $bn->var] + grad(new Sum(new Mul($bn, $I['r'])), ['x' => $I['x'], 'w' => $I['w'], 'b' => $I['b']]));
    $want = array_map('vis_flat', $ref->compute($g, $in));
    foreach ($targets as $label => $opts) {
        $n++;
        $got = array_map('vis_flat', (new Skein\Project(backend: 'ggml', options: $opts))->compute($g, $in));
        foreach ($want as $k => $wv) {
            $scale = max(1e-30, max(array_map('abs', $wv)));
            $worst = 0.0;
            foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v));
            if ($worst > 1e-4 * $scale)   /* (Float32: values about 100 lose about 1e-5 of the largest in x - mean) */ { $bad++; printf("%s, %s on %s: differs by %.3g of the largest%s\n", $name, array_keys($g->outputs)[$k], $label, $worst / $scale, vis_seed()); }
        }
    }
}
echo $bad ? "$bad of $n out of the contract\n" : "batch_norm and its gradient within the contract\n";
foreach (array_keys(array_filter($targets, fn($k) => !str_contains($k, '='), ARRAY_FILTER_USE_KEY)) as $d) {
    $nodes = [];
    foreach ([false, true] as $off) {
        putenv($off ? 'SKEIN_NO_BATCH_NORM_GRAD=1' : 'SKEIN_NO_BATCH_NORM_GRAD');
        $x = new Input('x', DType::Float32, [4, 16, 8, 8]);
        $bn = new BatchNorm($x, vis_rand([16]), vis_rand([16]));
        $g = new Graph(grad(new Sum(new Mul($bn, $bn)), ['x' => $x]));
        $p = new Skein\Project(backend: 'ggml', options: ['device' => $d]);
        $p->compute($g, ['x' => vis_rand([4, 16, 8, 8])]);
        $nodes[] = $p->plan($g)['plans'][0]['info']['nodes'];
    }
    putenv('SKEIN_NO_BATCH_NORM_GRAD');
    echo "$d: fewer nodes than the decomposition's gradient: ", var_export($nodes[0] < $nodes[1], true), "\n";
}
?>
--EXPECTREGEX--
batch_norm and its gradient within the contract
(ggml-c(uda|pu):0: fewer nodes than the decomposition's gradient: true\n?)+
