--TEST--
ggml: (round 104) two plans of one graph at different row counts (static shapes: a plan per size) share its weights on the device: the second compile writes none (plan_info weights_uploaded 0, weights_shared the first's 4 MiB), and the device holds them once (the project: weights 4 MB). Checked because a first run at a new batch size was slow: the time went to each new plan's memory plan and ordering (0.2-0.5 s for the 35B), not to weights again
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip needs php-skein'); $g = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))); if (!$g) die('skip needs a GPU of the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 1024;
$w = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i) / 64, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul(new Input('x', DType::Float32, ['batch', $n]), $w))]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
foreach ([1, 3] as $r) $p->compute($g, ['x' => Buffer::fromString(str_repeat(pack('f', 0.5), $r * $n))->view(DType::Float32, [$r, $n])]);
foreach ($p->stats($g)['plans'] as $k => $pl) echo "plan ", $k + 1, ": written ", $pl['backend_info']['weights_uploaded'], ", shared ", $pl['backend_info']['weights_shared'], "\n";
preg_match('/^' . preg_quote($gpu) . ':.*\(weights ([0-9.]+ [KMG]B)/m', $p->explain(), $m);
echo "the device's weights: ", $m[1] ?? '?', "\n";
?>
--EXPECT--
plan 1: written 4194304, shared 0
plan 2: written 0, shared 4194304
the device's weights: 4 MB
