--TEST--
ggml-vulkan: a per-head RMSNorm, its weight and a rope with position + iota positions run as one kernel (RMS_NORM_MUL_ROPE): the plugin hands its graph to the backend's own graph_optimize (ggml-backend-impl.h of the pinned ggml tree) and makes the positions a leaf. If ggml drops graph_optimize or the plugin stops calling it, the fusion line is missing
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-vulkan:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-vulkan:0'); ?>
--ENV--
GGML_VK_PERF_LOGGER=1
GGML_VK_PERF_LOGGER_FREQUENCY=1
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{rms_norm, rope, permute_dims, reshape, arange};
$x = new Input('x', DType::Float32, [1, 1, 8, 128]);
$pos = new Input('pos', DType::Int64, [1]);
$w = Buffer::fromString(pack('g*', ...array_fill(0, 128, 1.5)))->view(DType::Float32, [128]);
$q = permute_dims(rms_norm($x, $w, 1e-6), [0, 2, 1, 3]);
$positions = reshape($pos, [1]) + arange(0, 1, 1, DType::Int64);
$y = permute_dims(rope($q, $positions, 1e6), [0, 2, 1, 3]);
$g = (new Graph(['y' => $y + 0.0]))->withBackend('ggml', ['device' => 'ggml-vulkan:0']);
for ($i = 0; $i < 2; $i++) $g->compute(['x' => Buffer::fromString(pack('g*', ...array_map('sin', range(1, 1024))))->view(DType::Float32, [1, 1, 8, 128]), 'pos' => Buffer::fromString(pack('q', 5))->view(DType::Int64, [1])]);
echo "done\n";
?>
--EXPECTF--
%ARMS_NORM_MUL_ROPE%Adone
