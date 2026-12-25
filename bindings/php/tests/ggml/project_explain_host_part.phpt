--TEST--
project (compiler round 8): explain() says where a model's memory is. A model whose placement runs part of it on the CPU within the card's budget was reported as "all of it (600 MB) on ggml-cuda:0": the card's part named as the whole, and the rest (92 MB of a UNet's working memory in host memory, five hand-overs a run) not said. The line now gives the card's part and what is in host memory
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
$N = 4096;   // two weights of 64 MB
$w = fn(float $v) => Buffer::fromString(str_repeat(pack('g', $v), $N * $N))->view(DType::Float32, [$N, $N]);
$x = new Input('x', DType::Float32, [8, $N]);
$g = new Graph(['y' => new Tanh(new MatMul(new Tanh(new MatMul($x, $w(0.001))), $w(0.002)))]);
$in = ['x' => Buffer::fromString(str_repeat(pack('g', 0.5), 8 * $N))->view(DType::Float32, [8, $N])];
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$devices = ["ggml:$cuda", 'ggml:ggml-cpu:0'];
// what the card holds of it without a budget, and a budget with room for one of the two weights
$free = new Project(backend: 'auto', options: ['devices' => $devices]);
$free->compute($g, $in);
/* (cleanup 4) what the card holds for ggml beside the plans as it is after the run (the stage's "fixed" and "temporaries", measured: the run grew
 * them; its "workspace" is the figure the plan was made with, before), which a budget counts */
$st = array_values(array_filter($free->placement($g)['stages'], fn($s) => $s['target'] === "ggml:$cuda"));
$whole = $st[0]['weights'] + $st[0]['state'] + $st[0]['activations'] + $st[0]['temporaries'] + $st[0]['fixed'];
echo "without a budget: ", count($free->placement($g)['stages']) === 1 && $st ? "all on the card" : "not all on the card", "\n";
$p = new Project([$cuda => ['budget' => (string)($whole - 48 * 1048576)], 'ggml:ggml-cpu:0']);
$p->add($g, name: 'm', rank: 'normal', backend: 'auto', options: ['devices' => $devices]);
$y = $p->compute($g, $in);
$on = array_count_values(array_column(array_filter($p->placement($g)['stages'], fn($s) => $s['operations'] > 0), 'target'));
echo "with the budget: ", isset($on["ggml:$cuda"], $on['ggml:ggml-cpu:0']) ? "the card and the CPU" : json_encode($on), "\n";
$e = $p->explain();
preg_match("/^\\s*'m' \\([^\\n]* of it on [^\\n]*$/m", $e, $l); $line = $l[0] ?? $e;
echo "explain() names the card's part and the host's: ", preg_match('/ of it on (ggml-)?' . preg_quote(substr($cuda, 5), '/') . ', [0-9.]+ [KMG]B in host memory \\(its placement runs that part on /', $line) && !str_contains($line, 'all of it') ? "yes" : "no: $line", "\n";
?>
--EXPECT--
without a budget: all on the card
with the budget: the card and the CPU
explain() names the card's part and the host's: yes
