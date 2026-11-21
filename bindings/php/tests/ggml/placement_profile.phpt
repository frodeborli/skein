--TEST--
ggml: a device profile changes where a placement runs, never what it computes (round 86: with a profile that made the GPU look fast and the host slow, steps the plugin cannot run went to ggml-cuda): a named operation whose decomposition it cannot run (softmax of Float64 values) stays off it, and a stage it refuses for a run's values (an Int64 input past what its Float32 arithmetic holds) runs on the host; the results are the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
error_reporting(E_ALL & ~E_NOTICE);   /* (the profile's fingerprint is not this machine's: a notice) */
putenv('SKEIN_PROFILE=' . dirname(__DIR__, 4) . '/tools/placement-skew-profile.json');
use Buffers\{Buffer, DType};
use Skein\{Add, Cast, Graph, Input, Mul, Parameter, Project, Softmax, Sum};
$x = new Input('x', DType::Int8, []);
$y = new Input('y', DType::Int64, [3]);
$graph = new Graph([
    'total' => new Sum(new Add(new Parameter(Buffer::fromString(pack('q*', 5592279, 5592280, 5592281))->view(DType::Int64, [3]), 'c', false), new Cast($x, DType::Int64))),   /* (16777221: past 2^24) */
    'sq' => new Mul($y, $y),
    'sm' => new Softmax(new Input('z', DType::Float64, [4]), -1),
]);
$in = ['x' => Buffer::fromString(pack('c', 127))->view(DType::Int8, []), 'y' => Buffer::fromString(pack('q*', 16384, 3, -4097))->view(DType::Int64, [3]),
    'z' => Buffer::fromString(pack('e*', 0.5, -1.25, 3.0, 1e-3))->view(DType::Float64, [4])];
$want = array_map(fn($t) => $t->jsonSerialize(), (new Project(backend: 'reference'))->compute($graph, $in));
echo json_encode($want), "\n";
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $pa = new Project(backend: 'auto', options: ['devices' => ["ggml:$d", 'reference:cpu']]);
    $got = array_map(fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize(), $pa->compute($graph, $in));
    $again = array_map(fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize(), $pa->compute($graph, $in));
    echo $d, ': ', $got === $want && $again === $want ? 'as the reference' : json_encode($got) . ' ' . json_encode($again), "\n";
}
?>
--EXPECTREGEX--
\[16777221,\[268435456,9,16785409\],\[0\.0716[0-9]+,0\.0124[0-9]+,0\.8724[0-9]+,0\.0434[0-9]+\]\]
(ggml-[a-z]+:\d+: as the reference\n?)+
