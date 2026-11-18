--TEST--
ggml: placement() reports the casts the plugin absorbs into their readers (a Float16 value widened on load, a Q8_1 quantisation and its dequantisation), and the result is the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul};
$x = new Input('x', DType::Float16, [1, 64]); $w = new Input('w', DType::Float32, [64, 32]);
$graph = new Graph(['y' => new MatMul(new Cast(new Cast(new Cast($x, DType::Float32), 'q8_1'), DType::Float32), $w)]);
$in = ['x' => (new Cast(Buffer::fromString(pack('g*', ...array_map(fn($k) => sin($k), range(1, 64))))->view(DType::Float32, [1, 64]), DType::Float16))->compute(),
    'w' => Buffer::fromString(pack('g*', ...array_map(fn($k) => cos($k), range(1, 64 * 32))))->view(DType::Float32, [64, 32])];
$want = (new Project(backend: 'reference'))->compute($graph, $in)[0]->jsonSerialize()[0];
foreach (Skein\backends()['ggml'] as $d) {
    $pa = new Project(backend: 'auto', options: ['devices' => ["ggml:$d"]]);
    $got = $pa->compute($graph, $in)[0]->to(Buffers\CpuDevice::get())->jsonSerialize()[0];
    $err = 0; foreach ($want as $k => $v) $err = max($err, abs($v - $got[$k]));
    echo $d, ': ', implode('; ', $pa->placement($graph)['ran'][0]['named']), $err < 1e-3 ? '' : " (differs by $err)", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: cast to float32: fused \(a Float16 value its readers widen on load\); cast to q8_1: fused \(held as Q8_0 by ggml's quantiser: ggml's integer products requantise it exactly, the others dequantise it on load\); cast to float32: fused \(the dequantisation of a Q8_1 value: what its product reads\)\n?)+
