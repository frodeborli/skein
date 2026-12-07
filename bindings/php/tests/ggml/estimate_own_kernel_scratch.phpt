--TEST--
placement (widen round 12): what the plugin's own kernels on ggml-cuda stage outside the graph's memory (vision.cu's scratch: a Float32
conv2d's columns of whole samples, conv2d_grad's columns of x and of their gradient) is in the plan's memory (plan info "scratch_bytes",
backend_bytes) and in the placement's estimate. Round 11 counted no columns for the own Float32 kernel and the plan reported none, so
neither side saw up to 128 MB a convolution (256 MB a gradient); a 1 x 1 convolution of stride 1 stages none
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Conv2d, Graph, Input, Mul, Project, Sum};
use function Skein\grad;
$rand = fn(array $s) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37), range(1, array_product($s)))))->view(DType::Float32, $s);
[$N, $C, $H, $O] = [8, 32, 32, 32];
$cases = [
    '3 x 3 convolution' => [3, 1, false, fn($K, $M) => min($N, intdiv(128 << 20, 4 * $K * $M)) * $K * $M * 4],
    '1 x 1 convolution' => [1, 0, false, fn($K, $M) => 0],
    '3 x 3 gradient' => [3, 1, true, fn($K, $M) => ($K + $O) * $M * 4 * min($N, intdiv(256 << 20, 4 * ($K + $O) * $M))],
];
foreach ($cases as $what => [$k, $pad, $train, $want]) {
    $x = new Input('x', DType::Float32, [$N, $C, $H, $H]);
    $w = new Input('w', DType::Float32, [$O, $C, $k, $k]);
    $y = new Conv2d($x, $w, null, 1, $pad);
    $g = $train ? new Graph(grad(new Sum(new Mul($y, new Input('r', DType::Float32, [$N, $O, $H, $H]))), ['x' => $x, 'w' => $w])) : new Graph(['y' => $y]);
    $in = ['x' => $rand([$N, $C, $H, $H]), 'w' => $rand([$O, $C, $k, $k])] + ($train ? ['r' => $rand([$N, $O, $H, $H])] : []);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']], matmulPrecision: 'highest');
    $p->compute($g, $in);
    $pl = $p->placement($g, $in);
    $s = $pl['stages'][0];
    $r = $pl['ran'][0];
    $pg = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'highest');   // (the plan's own report: one device)
    $pg->compute($g, $in);
    $info = $pg->plan($g)['plans'][0]['info'];
    $scratch = $info['scratch_bytes'];
    $expect = $want($C * $k * $k, $H * $H);
    printf("%s: scratch as the kernel stages it: %s; in the plan's memory: %s; estimate an upper bound: %s\n", $what, var_export($scratch === $expect, true),
        var_export($r['backend_bytes'] >= $scratch + $info['graph_bytes'], true), var_export($s['weights'] + $s['state'] + $s['activations'] >= $r['backend_bytes'] + $s['state'], true));
    if (getenv('SKEIN_TEST_VERBOSE')) printf("  scratch %d (want %d), backend %d, estimate %d (acts %d, decomp %d)\n", $scratch, $expect, $r['backend_bytes'], $s['weights'] + $s['state'] + $s['activations'], $s['activations'], $s['acts_decomp']);
}
?>
--EXPECT--
3 x 3 convolution: scratch as the kernel stages it: true; in the plan's memory: true; estimate an upper bound: true
1 x 1 convolution: scratch as the kernel stages it: true; in the plan's memory: true; estimate an upper bound: true
3 x 3 gradient: scratch as the kernel stages it: true; in the plan's memory: true; estimate an upper bound: true
