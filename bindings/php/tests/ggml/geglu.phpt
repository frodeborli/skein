--TEST--
ggml-cuda: GEGLU of a Float16 weight's product of many rows, f = x @ W^T + b, f[..., :D] * gelu(f[..., D:]), is one own node (vision.cu: the product into scratch memory, one pass) and equals the reference within 2e-3 of the largest value; the shapes that are not the pattern (f read by something else, the halves the other way round, the tanh gelu, few rows) run as before and equal it too
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) echo 'skip no ggml-cuda'; ?>
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Gelu, Graph, Input, MatMul, Permute, Slice, Sum};

$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0; $own = [];
$whole = fn(int $nd) => array_fill(0, $nd - 1, [null, null]);
$cases = [];   /* name => [x's shape, D, what is built from f] */
$geglu = fn($f, $nd, $D) => new Slice($f, [...$whole($nd), [0, $D]]) * new Gelu(new Slice($f, [...$whole($nd), [$D, 2 * $D]]));
foreach (['[2, 100, 33] -> 2 x 35' => [[2, 100, 33], 35], '[128, 16] -> 2 x 1' => [[128, 16], 1], '[1, 2, 96, 64] -> 2 x 128' => [[1, 2, 96, 64], 128], '[1000, 7] -> 2 x 3' => [[1000, 7], 3]] as $name => [$xs, $D])
    $cases[$name] = [$xs, $D, $geglu];
$cases['gelu(a) * b (the product commuted)'] = [[2, 100, 33], 35, fn($f, $nd, $D) => new Gelu(new Slice($f, [...$whole($nd), [$D, 2 * $D]])) * new Slice($f, [...$whole($nd), [0, $D]])];
$cases['not: few rows'] = [[2, 50, 33], 35, $geglu];
$cases['not: the halves the other way round'] = [[2, 100, 33], 35, fn($f, $nd, $D) => new Slice($f, [...$whole($nd), [$D, 2 * $D]]) * new Gelu(new Slice($f, [...$whole($nd), [0, $D]]))];
$cases['not: f read by a sum too'] = [[2, 100, 33], 35, fn($f, $nd, $D) => $geglu($f, $nd, $D) + new Sum($f, [-1], true)];
$cases['not: the tanh gelu'] = [[2, 100, 33], 35, fn($f, $nd, $D) => new Slice($f, [...$whole($nd), [0, $D]]) * new Gelu(new Slice($f, [...$whole($nd), [$D, 2 * $D]]), approximate: true)];
foreach ($cases as $name => [$xs, $D, $build]) {
    $K = end($xs);
    $in = ['x' => vis_rand($xs, 1.5)];
    $f = new MatMul(new Input('x', DType::Float32, $xs), new Permute(vis_rand([2 * $D, $K], 0.5, DType::Float16), [1, 0])) + vis_rand([2 * $D]);
    $g = new Graph(['y' => $build($f, count($xs), $D)]);
    $want = vis_flat($ref->compute($g, $in)[0]);
    $scale = max(array_map('abs', $want));
    foreach (['' => [], ' linear_kernel=off' => ['linear_kernel' => 'off'], ' f16_sums=on' => ['f16_sums' => 'on']] as $label => $opts) {   /* (f16_sums: Float16 sums, 2e-2) */
        $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $opts);
        $got = vis_flat($p->compute($g, $in)[0]);
        if ($label === '') { $bi = $p->stats($g)['plans'][0]['backend_info']; $own[] = ($bi['own_nodes'] ?? 0) - ($bi['gen_kernels'] ?? 0); }   /* (the plugin's own kernels: not generated ones, compiler round 2) */
        $n++;
        $d = 0.0;
        foreach ($want as $j => $v) $d = max($d, abs($v - $got[$j]));
        if (!($d <= ($label === ' f16_sums=on' ? 2e-2 : 2e-3) * $scale) || count($got) !== count($want)) { $bad++; printf("%s%s: differs by %.3g (largest value %.3g)\n", $name, $label, $d, $scale); }
    }
}
echo $bad ? "$bad of $n cases out of tolerance" . vis_seed() . "\n" : "every case within tolerance\n";
echo 'own nodes: ', json_encode($own), "\n";
?>
--EXPECT--
every case within tolerance
own nodes: [1,1,1,1,1,0,1,1,1]
