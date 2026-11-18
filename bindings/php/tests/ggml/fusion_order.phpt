--TEST--
ggml-vulkan: the plugin builds its nodes in the shapes and order ggml fuses: a per-head RMSNorm, its weight and a rope with position + iota positions as one kernel (RMS_NORM_MUL_ROPE), and the keys' norm, weight and rope with the write into a cache kept by positions (RMS_NORM_MUL_ROPE_VIEW_SET_ROWS); the result is the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-vulkan:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-vulkan:0'); ?>
--ENV--
GGML_VK_PERF_LOGGER=1
GGML_VK_PERF_LOGGER_FREQUENCY=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, AttentionKv, Cast, Permute, Reshape, RmsNorm, Rope};

$I = ['q' => new Input('q', DType::Float32, [1, 1, 8, 128]), 'k' => new Input('k', DType::Float32, [1, 1, 2, 128]), 'v' => new Input('v', DType::Float32, [1, 1, 256]),
    'kc' => new Input('kc', DType::Float16, [1, 64, 2, 128]), 'vc' => new Input('vc', DType::Float16, [1, 64, 2, 128]), 'pos' => new Input('pos', DType::Int64, [1])];
$w = Buffer::fromString(pack('g*', ...array_fill(0, 128, 1.5)))->view(DType::Float32, [128]);
$positions = new Reshape($I['pos'], [1]) + new Arange(0, 1, 1, DType::Int64);
$q = new Reshape(new Permute(new Rope(new Permute(new RmsNorm($I['q'], $w, 1e-6), [0, 2, 1, 3]), $positions, 1e6), [0, 2, 1, 3]), [1, 1, 8 * 128]);
$k = new Reshape(new Permute(new Rope(new Permute(new RmsNorm($I['k'], $w, 1e-6), [0, 2, 1, 3]), $positions, 1e6), [0, 2, 1, 3]), [1, 1, 2 * 128]);
[$a, $kc, $vc] = array_values((new AttentionKv($q, new Cast($k, DType::Float16), new Cast($I['v'], DType::Float16), $I['kc'], $I['vc'], $I['pos'], 8, 2, null, 0, 'positions'))->results);
$graph = new Graph(['a' => $a, 'out.kc' => $kc, 'out.vc' => $vc]);
$in = ['q' => nop_rand([1, 1, 8, 128]), 'k' => nop_rand([1, 1, 2, 128]), 'v' => nop_rand([1, 1, 256]), 'kc' => nop_rand([1, 64, 2, 128], 1, DType::Float16),
    'vc' => nop_rand([1, 64, 2, 128], 1, DType::Float16), 'pos' => Buffer::fromString(pack('q', 5))->view(DType::Int64, [1])];
$want = nop_flat((new Project(backend: 'reference'))->compute($graph, $in)[0]);
$got = nop_flat((new Project(backend: 'ggml', options: ['device' => 'ggml-vulkan:0']))->compute($graph, $in)[0]);
$d = 0; foreach ($want as $j => $x) $d = max($d, abs($x - $got[$j]));
echo $d < 1e-2 ? "as the reference\n" : "differs by $d\n";
?>
--EXPECTF--
%ARMS_NORM_MUL_ROPE %ARMS_NORM_MUL_ROPE_VIEW_SET_ROWS %Aas the reference
