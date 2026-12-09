--TEST--
Skein\Project (tp round 2): a model that one card does not hold, arranged over two cards and the CPU, is given each card's part of it in explain()
and its caps. The arrangement took the estimate's part on the first card for the whole model: "all of it (5.56 GB) on ggml-cuda:0" for
Llama-3.1-8B over three L4s, and the other cards were left caps of one byte. Simulated: two 64 MB cards, a model of 24 layers of 4 MB
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
ini_set('memory_limit', '512M');
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$zeros = fn(array $shape) => Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape);
$h = new Input('x', DType::Float32, ['n', 1024]);
for ($i = 0; $i < 24; $i++) $h = new MatMul($h, $zeros([1024, 1024])) + 1.0;
$g = (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]);
$card = ['kind' => 'cuda', 'memory' => '64M', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]];
$sim = ['cardA' => $card, 'cardB' => $card, 'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]]];
$p = new Project(backend: 'auto', options: ['devices' => ['cardA', 'cardB', 'host'], 'simulate' => $sim]);
$p->add($g, name: 'big');
$pl = $p->placement($g);
$on = []; foreach ($pl['stages'] as $s) $on[$s['device']] = ($on[$s['device']] ?? 0) + ($s['op_counts']['matmul'] ?? 0);
echo 'placed on both cards: ', ($on['cardA'] ?? 0) > 0 && ($on['cardB'] ?? 0) > 0 && array_sum($on) === 24 ? 'yes' : json_encode($on), "\n";
$line = preg_match("/'big' \(.*?\): (.*)/", $p->explain(), $m) ? $m[1] : '(no arrangement line)';
echo preg_replace('/\d+(\.\d+)? MB/', 'N MB', $line), "\n";
?>
--EXPECT--
placed on both cards: yes
N MB of it on cardA; the rest (N MB) on cardB
