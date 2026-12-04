--TEST--
ggml: (round 104) a skein-node's memory budget (--memory) is enforced: a compile whose plan holds more than the budget is refused with an error naming the node and its budget; the node then holds nothing
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul};

$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--memory', '64k']);
node_client($addr, $secret);
$n = 256;
$w = Buffer::fromString(str_repeat(pack('f', 0.5), $n * $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $n]), $w)]);
$p = new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']);
try { $p->compute($g, ['x' => Buffer::fromString(str_repeat(pack('f', 1), $n))->view(DType::Float32, [1, $n])]); echo "no error\n"; }
catch (Throwable $e) { echo $e->getMessage(), "\n"; }
?>
--EXPECTF--
%sskein-node n1: its memory budget (65.5 kB) is full: 0.0 kB held, %s more asked%s
