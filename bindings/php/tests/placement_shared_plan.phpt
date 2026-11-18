--TEST--
placement: graphs of the same structure over the same captured tensors share one plan of the placer (the plan cache); placement() of a later graph, after the graph that made the plan is gone, reads sizes through the plan's program, whose expressions the plan holds (they were read freed: a crash after a Generator remade its decoder)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{MatMul, Softmax};

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
$sim = [
    'a' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'reference', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'b' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'reference', 'bw_gbps' => 40, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
$w = [zeros([64, 64]), zeros([64, 64])];
$make = function () use ($w, $sim) {
    $h = new Input('x', DType::Float32, ['batch', 64]);
    foreach ($w as $m) $h = new Softmax(new MatMul($h, $m), -1);
    return new Graph(['y' => $h]);
};
$x = zeros([3, 64]);
for ($round = 0; $round < 3; $round++) {
    $g = $make();
    $pr = new Skein\Project(backend: 'auto', options: ['devices' => ['a', 'b'], 'simulate' => $sim]);
    $p = $pr->placement($g, ['x' => $x]);
    echo "round $round: ", count($p['stages']), " stage(s)\n";
    unset($g, $p, $pr);
    gc_collect_cycles();
}
?>
--EXPECT--
round 0: 1 stage(s)
round 1: 1 stage(s)
round 2: 1 stage(s)
