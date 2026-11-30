--TEST--
placement: a small product placed on the CPU device because the plan estimates it faster there, with a GPU listed that could run it, is a choice that the placement's explanation states, not a warning ("runs 1 matrix multiplications on the CPU although GPUs are listed" on every small compute of the default project); the warning stays for products no GPU listed runs or holds
--SKIPIF--
<?php
if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu')));
if (!$gpu) die('skip no ggml GPU device');
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input, MatMul, Project, Tanh};
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu')))[0];
$p = new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu", 'ggml:ggml-cpu:0']]);
$x = new Input('x', DType::Float32, [2, 2]);
$g = new Graph(['y' => new Tanh(new MatMul($x, T(DType::Float32, [2, 2], [1, 0, 0, 1])))]);
$in = ['x' => T(DType::Float32, [2, 2], [1, 2, 3, 4])];
$warnings = [];
set_error_handler(function (int $no, string $msg) use (&$warnings) { $warnings[] = $msg; return true; }, E_WARNING);
$y = $p->compute($g, $in)[0];
restore_error_handler();
echo 'values: ', near($y->toArray(), [[tanh(1), tanh(2)], [tanh(3), tanh(4)]], 1e-6) ? 'as tanh' : json_encode($y->toArray()), "\n";
echo 'warnings about the CPU: ', count(array_filter($warnings, fn($w) => str_contains($w, 'matrix multiplications'))), "\n";
$pl = $p->placement($g, $in);
$cpu_mm = false;
foreach ($pl['stages'] as $st) if (str_contains($st['device'] ?? '', 'cpu') && ($st['op_counts']['matmul'] ?? 0) > 0) $cpu_mm = true;
$why = implode("\n", $pl['explain']);
echo 'the explanation states the choice where the product is on the CPU: ', !$cpu_mm || str_contains($why, 'the plan estimated the CPU faster for them') ? 'yes' : "no\n" . $why, "\n";
?>
--EXPECT--
values: as tanh
warnings about the CPU: 0
the explanation states the choice where the product is on the CPU: yes
