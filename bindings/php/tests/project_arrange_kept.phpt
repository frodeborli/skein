--TEST--
Skein\Project: a model kept where it was arranged (not measured yet) says its words once, and holds its memory for the models after it.
Three models of 160 MB over a simulated card of 256 MB and the CPU: the second is given what is left of the card and the rest goes to the CPU; adding the third arranges again, keeping the second.
Before: the second's line said "the rest (...)" again at each arrangement, and the third's line said the card's budget held 'a' only (the kept 'b' was not counted).
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
ini_set('memory_limit', '2G');
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$model = function () {
	$h = new Input('x', DType::Float32, ['n', 2048]);
	for ($i = 0; $i < 10; $i++) $h = new MatMul($h, Buffer::fromString(str_repeat("\0", 2048 * 2048 * 4))->view(DType::Float32, [2048, 2048])) + 1.0;
	return (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]);
};
$card = ['kind' => 'cuda', 'memory' => '256M', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]];
$sim = ['card' => $card, 'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]]];
$p = new Project(backend: 'auto', options: ['devices' => ['card', 'host'], 'simulate' => $sim]);
$gs = [];
foreach (["a", "b", "c"] as $n) { $gs[] = $g = $model(); $p->add($g, name: $n); $p->placement($g); }
$ex = $p->explain();
$line = fn($n) => preg_match("/'$n' \(.*?\): (.*)/", $ex, $m) ? $m[1] : '(none)';
echo "b: ", substr_count($line('b'), 'the rest ('), " 'the rest'\n";
echo "c: ", preg_match("/its budget holds ('[a-z]'(, '[a-z]')*)/", $line('c'), $m) ? $m[1] : $line('c'), "\n";
?>
--EXPECT--
b: 1 'the rest'
c: 'a', 'b'
