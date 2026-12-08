--TEST--
placement (archs round 9): weights a project holds on a GPU for one graph cost another graph of the same weights nothing there, and they take
their part of that GPU's cap whether the second graph reads them or not. gpt-oss-120b's decode and prefill graphs were cut at different layers: the
second's 2.17 GB of weights not held by the first did not fit the full 3090 ("no memory on ggml-cuda:0 for the weights"). Here twelve 4 MB layers
over a GPU capped at 40 MB (beyond its workspace) and ggml-cpu:0: a 256-row graph puts a few layers on the GPU; a 1-row graph alone would put 36 MB
there, which with the first's 12 MB is over the cap. The second graph's placement comes from the project's own accounting (what its other graphs
hold, memory()), not from the device
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$g = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')));
if (!$g || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs a ggml GPU with memory of its own and ggml-cpu:0 (Metal shares host memory: the placement keeps these layers on one device)'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute, Tanh};
$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')))[0];
$K = 1024; $L = 12;   // twelve layers of 4 MB
$W = []; for ($l = 0; $l < $L; $l++) $W[] = Buffer::fromString(str_repeat(pack('g*', ...array_map(fn($i) => sin($i * 0.37 + $l) / 64, range(0, $K - 1))), $K))->view(DType::Float32, [$K, $K]);
$mk = function (int $rows) use ($W, $K) { $h = new Input('x', DType::Float32, [$rows, $K]); foreach ($W as $w) $h = new Tanh(new MatMul($h, new Permute($w, [1, 0]))); return new Graph(['y' => $h]); };
$x = fn(int $rows) => Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i * 0.11), range(0, $rows * $K - 1))))->view(DType::Float32, [$rows, $K]);
$onGpu = fn(array $pl, string $k) => array_sum(array_map(fn($s) => $s['target'] === "ggml:$gpu" ? ($s[$k] ?? 0) : 0, $pl['stages']));
$ws = max(array_map(fn($s) => $s['target'] === "ggml:$gpu" ? $s['workspace'] : 0, (new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu", 'ggml:ggml-cpu:0']]))->placement($mk(1), ['x' => $x(1)])['stages']));
$cap = $ws + 40 * 1048576;
$p = new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu" => $cap, 'ggml:ggml-cpu:0']]);
$ref = new Project(backend: 'reference');
$same = function ($a, $b) { foreach ($a as $r => $row) foreach ($row as $c => $v) if (abs($v - $b[$r][$c]) > 1e-3) return false; return true; };
$ga = $mk(256);   // (@: the warning that matrix products run on the CPU although a GPU is listed)
$pa = $p->placement($ga, ['x' => $x(256)]);
[$ya] = array_values(@$p->compute($ga, ['x' => $x(256)]));
$gb = $mk(1);   // (the first graph stays: its weights stay held)
$pb = $p->placement($gb, ['x' => $x(1)]);
[$yb] = array_values(@$p->compute($gb, ['x' => $x(1)]));
$a = $onGpu($pa, 'weights'); $bNew = $onGpu($pb, 'weights') - $onGpu($pb, 'weights_held');
printf("first: %s on the GPU; results %s\n", $a > 0 && $a < $L * $K * $K * 4 ? 'some layers' : "not some layers ($a)", $same($ya->toArray(), $ref->compute($ga, ['x' => $x(256)])[0]->toArray()) ? 'equal the reference' : 'differ');
printf("second: reads the first's weights there: %s; the GPU holds the two within its cap: %s; results %s\n", $onGpu($pb, 'weights_held') > 0 ? 'yes' : 'no',
    $a + $bNew <= 40 * 1048576 ? 'yes' : sprintf('no (%.0f MB + %.0f MB new)', $a / 1048576, $bNew / 1048576), $same($yb->toArray(), $ref->compute($gb, ['x' => $x(1)])[0]->toArray()) ? 'equal the reference' : 'differ');
// one graph whose input outgrows the size it was placed for (1 row, then 256): placed again. (archs round 10) its stages are freed before the
// new ones are made (make_placement()), so the new placement counts none of their weights as held (round 9 counted them, and a placement made
// again after a stage needed more than estimated cut the program around weights it had just freed); it stays within the cap
$q = new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu" => $cap, 'ggml:ggml-cpu:0']]);
$h = new Input('x', DType::Float32, ['rows', $K]); foreach ($W as $w) $h = new Tanh(new MatMul($h, new Permute($w, [1, 0])));
$gs = new Graph(['y' => $h]);
@$q->compute($gs, ['x' => $x(1)]);
$p1 = $q->placement($gs, ['x' => $x(1)]);
$p2 = $q->placement($gs, ['x' => $x(256)]);
[$ys] = array_values(@$q->compute($gs, ['x' => $x(256)]));
$a = $onGpu($p1, 'weights'); $bNew = $onGpu($p2, 'weights') - $onGpu($p2, 'weights_held');
printf("one graph placed again for a larger input: its own stages counted as held: %s; within the cap: %s; results %s\n", $onGpu($p2, 'weights_held') > 0 ? 'yes' : 'no',
    $onGpu($p2, 'weights') <= 40 * 1048576 ? 'yes' : sprintf('no (%.0f MB)', $onGpu($p2, 'weights') / 1048576), $same($ys->toArray(), $ref->compute($gs, ['x' => $x(256)])[0]->toArray()) ? 'equal the reference' : 'differ');
?>
--EXPECT--
first: some layers on the GPU; results equal the reference
second: reads the first's weights there: yes; the GPU holds the two within its cap: yes; results equal the reference
one graph placed again for a larger input: its own stages counted as held: no; within the cap: yes; results equal the reference
