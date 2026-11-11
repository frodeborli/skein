--TEST--
ggml: placement() of a graph whose argmax only the plugin's pattern runs (the steps alone it cannot run) works: the plugin's units keep the pattern in one stage and the planner asks about it whole; the result is the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{arange, cast, equal, matmul, max, neg, reshape, where};
$n = 4096;
$x = new Input('x', DType::Float32, [1, 64]);
$l = matmul($x, new Input('w', DType::Float32, [64, $n]));
$idx = reshape(arange(0, $n, 1, DType::Int32), [1, $n]);
$graph = new Graph(['i' => cast(neg(max(neg(where(equal($l, max($l, -1, true)), $idx, $n)), -1)), DType::Int64)]);
mt_srand(9);
$in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, 64))))->view(DType::Float32, [1, 64]),
    'w' => Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, 64 * $n))))->view(DType::Float32, [64, $n])];
$want = $graph->withBackend('reference')->compute($in)[0]->jsonSerialize()[0];
foreach (Skein\backends()['ggml'] as $d) {
    $g = $graph->withBackend('auto', ['devices' => ["ggml:$d"]]);
    $p = $g->placement();
    $got = $g->compute($in)[0]->to(Buffers\CpuDevice::get())->jsonSerialize()[0];
    echo $d, ': ', count($p['stages']), ' stage, ', $got === $want ? 'as the reference' : "$got, want $want", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: 1 stage, as the reference\n?)+
