--TEST--
placement (archs round 13): a quantised weight's chain (take of the rows, cast, reshape, permute) that the products read as blocks (numerics llama.cpp) is counted at its blocks' bytes, once, in the time estimate; as it was, the Float32 rows and each step were counted (13 ms for 0.6 MB of blocks at 1 GB/s: gpt-oss-20b's experts on a CPU looked 20 times slower, and the plan that keeps them there never won). With numerics exact the cast is made, and counted
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Cast, MatMul, Permute, Reshape, Take, Quantized};

[$T, $k, $E, $I, $H] = [1, 8, 64, 512, 256];   // 8 of 64 experts of 512 x 256 in Q4_0: 590 KB of blocks are read, 4.2 MB as Float32
$bytes = str_repeat("\0", $E * $I * ($H / 32) * 18);
$q = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_0', [$E, $I, $H]);
$x = new Input('x', DType::Float32, [$T, 1, 1, $H]);
$ids = new Input('ids', DType::Int32, [$T * $k]) + 0;
$y = new MatMul($x, new Permute(new Reshape(new Cast(new Take($q, $ids, 0), DType::Float32), [$T, $k, $I, $H]), [0, 1, 3, 2]));
$sim = ['a' => ['kind' => 'cpu', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 1, 'link_gbps' => 24]];
foreach (['llama.cpp', 'exact'] as $numerics) {
    $pr = new Skein\Project(backend: 'auto', options: ['devices' => ['a' => '1G'], 'simulate' => $sim]);
    $g = new Graph(['y' => $y]);
    $pr->add($g, numerics: $numerics);
    $ms = $pr->placement($g)['stages'][0]['seconds'] * 1e3;
    echo $numerics, ': ', $ms < 1.5 ? 'under 1.5 ms' : ($ms > 5 ? 'over 5 ms' : 'between'), "\n";
}
?>
--EXPECT--
llama.cpp: under 1.5 ms
exact: over 5 ms
