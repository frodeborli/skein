--TEST--
placement: a Q8_1 quantisation and the cast that reads it stay in one stage (the planner never cuts between them, though the quantised value is the cheapest thing to hand over); the stages either side of the pair hold the weights by the memory caps
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Cast, MatMul};

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
$h = new Input('x', DType::Float32, [1, 1024]);
for ($i = 0; $i < 6; $i++) $h = new MatMul($h, zeros([1024, 1024])) + 1.0;   // 6 layers of 4 MB
$h = new Cast(new Cast($h, 'q8_1'), DType::Float32);                                   // the pair: 1,088 bytes cross after the quantisation, 4,096 before or after it
for ($i = 0; $i < 6; $i++) $h = new MatMul($h, zeros([1024, 1024])) + 1.0;
$sim = ['a' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24],
    'b' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24]];
$p = (new Skein\Project(backend: 'auto', options: ['devices' => ['a' => '44M', 'b' => '44M'], 'simulate' => $sim]))->placement((new Graph(['y' => $h])));
foreach ($p['stages'] as $s) echo $s['device'], ': matmul ', $s['op_counts']['matmul'] ?? 0, ', cast ', $s['op_counts']['cast'] ?? 0, "\n";
?>
--EXPECTF--
a: matmul %d, cast %r(0|2)%r
b: matmul %d, cast %r(0|2)%r
