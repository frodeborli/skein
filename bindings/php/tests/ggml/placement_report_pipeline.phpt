--TEST--
placement (backlog sprint): Project::placement() of a graph that has run, asked with no inputs, answers with the placement its runs used. A
graph with a batch dimension runs through its pipeline (its stages' graphs, which are not placed): nothing recorded that placement, and the report
planned the program afresh at unknown sizes, a plan no run uses ("reference:cpu", while the graph ran on ggml-cuda:0, or here on ggml-cpu:0)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip needs php-skein'); $d = Skein\backends()['ggml'] ?? []; if (!in_array('ggml-cpu:0', $d)) die('skip needs ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
error_reporting(E_ALL & ~E_NOTICE);   /* (the profile's fingerprint is not this machine's: a notice) */
putenv('SKEIN_PROFILE=' . dirname(__DIR__, 4) . '/tools/placement-skew-profile.json');
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
$n = 256;
$w = Buffer::fromString(str_repeat(pack('f', 0.001), $n * $n))->view(DType::Float32, [$n, $n]);
$x = new Input('x', DType::Float32, ['batch', $n]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0', 'reference:cpu']]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $w))]);
$p->compute($g, ['x' => Buffer::fromString(str_repeat(pack('f', 0.5), 2 * $n))->view(DType::Float32, [2, $n])]);
$ran = array_keys(array_filter($p->memory()['graphs'][0]['memory'] ?? [], fn($m) => $m['total'] > 0));   // where it ran: the devices that hold its plan
$said = array_values(array_unique(array_map(fn($s) => $s['target'], $p->placement($g)['stages'])));
echo "ran on: ", implode(' > ', $ran), "\n";
echo "placement() says: ", implode(' > ', $said), "\n";
?>
--EXPECT--
ran on: ggml:ggml-cpu:0
placement() says: ggml:ggml-cpu:0
