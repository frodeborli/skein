--TEST--
ggml-cuda (compiler 4): a run that writes a large state the caller holds on the device in place (a training step's weights and moments) keeps its graph buffer between runs on a device without a cap, and its CUDA graph is replayed. Before: the placement counted that state as held by the stages, against the memory the device had free when the plan was made (which was without it), found the device over its "cap" and gave the working memory back after every run; each run laid the graph out again at other addresses, and its graph was never replayed (Qwen3-0.6B's training step: 203 ms a step of 465)
--SKIPIF--
<?php require __DIR__ . '/oom.inc'; echo oom_skip(); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/oom.inc';
use Buffers\{Buffer, DType};
use Skein\{Add, Full, Graph, Input, MatMul, MatMulNbits, Mul, Project, Slice, Tanh};

$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0']]);   // (placed: the placement gives working memory back over a cap)
$info = function () use (&$g, $p) { $r = ['run_layouts' => 0, 'run_graph_replays' => 0]; foreach ($p->stats($g)['plans'] as $pl) foreach ($pl['stage_info'] ?? [$pl['backend_info'] ?? []] as $s) foreach ($r as $k => $_) { if (!isset($s[$k])) return null; $r[$k] += $s[$k]; } return $r; };
$f0 = oom_free();
$rows = intdiv((int)($f0 * 0.2), 4 << 20);   // rows of 2^20 Float32 elements: two of them more than a third of what is free (the run's values take as much again)
$n = 2 * $rows << 20;
$s = $p->compute(new Graph(['y' => new Full([$rows, 1 << 20], 1.0, DType::Float32)]))[0];   // the state, on the device
$s2 = $p->compute(new Graph(['y' => new Full([$rows, 1 << 20], 2.0, DType::Float32)]))[0];
echo "the state takes more than a third of the free memory: ", $n * 4 > (oom_free() + $n * 4) / 3 ? "yes" : "no", "\n";

// a small own node (the AWQ product) so that the run is captured whole, and the state's update written into the state
$N = 64; $K = 128; $nb = $K / 32;
mt_srand(5);
$qb = ''; for ($i = 0; $i < $N * $K / 2; $i++) $qb .= chr(mt_rand(0, 255));
$zb = ''; for ($i = 0; $i < $N * $nb / 2; $i++) $zb .= chr(mt_rand(0, 255));
$sv = []; for ($i = 0; $i < $N * $nb; $i++) $sv[] = mt_rand(100, 999) / 99991.0;
$q = Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]);
$z = Buffer::fromString($zb)->view(DType::UInt4, [$N, $nb]);
$sc = Buffer::fromString(pack('g*', ...$sv))->view(DType::Float32, [$N, $nb])->convert(DType::Float16);
$x = new Input('x', DType::Float16, [2, $K]);
$st = new Input('s', DType::Float32, [$rows, 1 << 20]);
$st2 = new Input('s2', DType::Float32, [$rows, 1 << 20]);
$g = new Graph(['s' => new Add(new Mul($st, 0.5), 1.0), 's2' => new Add($st2, 1.0), 'y' => new Tanh(new MatMulNbits($x, $q, $sc, $z, $N, $K, 32)), 'h' => new Slice($st, [[0, 1], [0, 4]])]);
$in = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.013), range(0, 2 * $K - 1))))->view(DType::Float32, [2, $K])->convert(DType::Float16);
$heads = [];
$hb = $p->compute(new Graph(['y' => new Full([1, 4], 0.0, DType::Float32)]))[0];
$yb = $p->compute(new Graph(['y' => new Full([2, $N], 0.0, DType::Float16)]))[0];   // (every output a destination: an output not asked for is not computed)
foreach (range(1, 6) as $k) {
    $p->computeInto($g, ['s' => $s, 's2' => $s2, 'h' => $hb, 'y' => $yb], ['x' => $in, 's' => $s, 's2' => $s2]);
    $heads[] = $hb->toArray()[0][0];
    if ($k === 3) $laid3 = $info()['run_layouts'] ?? null;
}
echo "the state as each run found it: ", json_encode($heads), "\n";   // 1, 1.5, 1.75, ...
$i = $info() ?? [];
printf("laid out again after the third run: %s; graphs replayed: %s\n", !isset($i['run_layouts']) ? 'not counted' : ($i['run_layouts'] === $laid3 ? 'no' : ($i['run_layouts'] - $laid3) . ' times'), $i['run_graph_replays'] >= 2 ? 'yes' : 'no');
?>
--EXPECT--
the state takes more than a third of the free memory: yes
the state as each run found it: [1,1.5,1.75,1.875,1.9375,1.96875]
laid out again after the third run: no; graphs replayed: yes
