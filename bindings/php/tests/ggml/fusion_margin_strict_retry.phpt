--TEST--
ggml-cuda (compiler 4): a plan made with fusion's memory margin (kernel.h FUSE_MEMORY_MARGIN) that does not fit its device is compiled once more with the rule without it (run.cpp prepare_fitting()), for that graph from then on: on a card filled until less than the plan's memory is free the strict plan is tried and, not fitting either, refused as not fitting; with the card free again the same graph runs its strict plan, the first plan's values (within rounding: other kernels), and another graph of the same operations its plan with the margin
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Arange, Graph, Input, MatMul, Project, Reshape, Sin, Softmax, Sum, Tanh};
/* fusion_peak_margin.phpt's graph: a group that raises fusion's peak within the margin, in a plan that holds 128 MB throughout */
$R = 1024; $D = 1024; $pr = 32768;
$gen = fn(array $sh, float $s) => (new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute(new Graph(['v' => new Reshape(new Sin(new Arange(1, array_product($sh) + 1, 1, DType::Float32) * 0.37) * $s, $sh)]), [])[0];
$graph = function () use ($R, $D, $pr) {
    $x = new Input('x', DType::Float32, [$R, $D]); $W = []; foreach (['w1', 'w2', 'w3'] as $k) $W[$k] = new Input($k, DType::Float32, [$D, $D]);
    $P = new Tanh(new Input('big', DType::Float32, [$pr, $D]));
    $x2 = $x + new Sum($P, [0], true);
    return new Graph(['P' => $P, 'out' => new Sum(new MatMul($x2, $W['w1']) * new MatMul($x2, $W['w3']), [1], true) * new MatMul($x, $W['w2']), 'sm' => new Softmax($W['w1'], -1)]);
};
$in = ['x' => $gen([$R, $D], 1.0), 'big' => $gen([$pr, $D], 1.0), 'w1' => $gen([$D, $D], 0.03), 'w2' => $gen([$D, $D], 0.031), 'w3' => $gen([$D, $D], 0.029)];
$plan = function (Project $p, Graph $g): array { foreach ($p->stats($g)['plans'] as $pl) if (isset($pl['fusion_peak_bytes'])) return [$pl['fusion_peak_bytes'][1] > $pl['fusion_peak_bytes'][0], $pl['backend_info']['graph_bytes']]; return [null, 0]; };
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$off = function (array $a, array $b): float { $m = max(array_map('abs', $b)); $d = 0.0; foreach ($a as $i => $v) $d = max($d, abs($v - $b[$i])); return $d / $m; };
$g = $graph(); $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$want = $host($p->compute($g, $in)[1]);
[$margin, $bytes] = $plan($p, $g);
echo "free card: ", $margin ? 'the plan with the margin' : 'a plan without it', "\n";
unset($p, $g);
$hog = oom_hog($bytes - (2 << 20));
$g = $graph(); $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
try { $p->compute($g, $in); echo "filled card: ran\n"; }
catch (Skein\DoesNotFitException $e) { echo "filled card: refused as not fitting\n"; }
$hog = [];
$got = $host($p->compute($g, $in)[1]);
[$margin] = $plan($p, $g);
echo "free card again, the same graph: ", $margin === false ? 'the strict plan' : 'the plan with the margin', ", ", ($o = $off($got, $want)) <= 1e-5 ? 'the values of the first plan' : sprintf('%.3g of the largest off', $o), "\n";
$g2 = $graph(); $p2 = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$p2->compute($g2, $in);
[$margin] = $plan($p2, $g2);
echo "another graph: ", $margin ? 'the plan with the margin' : 'a plan without it', "\n";
?>
--EXPECT--
free card: the plan with the margin
filled card: refused as not fitting
free card again, the same graph: the strict plan, the values of the first plan
another graph: the plan with the margin
