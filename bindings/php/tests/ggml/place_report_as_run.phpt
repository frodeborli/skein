--TEST--
placement (archs round 10): a placement never counts the stages of its own program as held, and Project::placement()'s report none of the
graph's own plans. Since 8b92973 a graph's own plans counted as held, the plan being placed included: when a stage needed more than estimated
(attempt 0), the plan was placed again with the weights of the stages it had just freed (make_placement() frees them before it makes the new ones)
taken as free and the GPU's usable memory less them, and it ended in another cut (here GPU, CPU, GPU). Project::placement() places a plan of its
own to report, and it counted the plan that runs as held (its 12 MB on the GPU) and showed another plan (Qwen2.5-0.5B under a 1500M budget:
two stages on the GPU instead of one, their workspace counted twice, skein-std ProjectTest)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
$g = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc') && !str_starts_with($d, 'ggml-metal')));
if (!$g || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs a ggml GPU with memory of its own and ggml-cpu:0'); ?>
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
$h = new Input('x', DType::Float32, ['rows', $K]); foreach ($W as $w) $h = new Tanh(new MatMul($h, new Permute($w, [1, 0])));
$g = new Graph(['y' => $h]);
$x = fn(int $rows) => Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i * 0.11), range(0, $rows * $K - 1))))->view(DType::Float32, [$rows, $K]);
$ws = max(array_map(fn($s) => $s['target'] === "ggml:$gpu" ? $s['workspace'] : 0, (new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu", 'ggml:ggml-cpu:0']]))->placement($g, ['x' => $x(1)])['stages']));
$p = new Project(backend: 'auto', options: ['devices' => ["ggml:$gpu" => $ws + 40 * 1048576, 'ggml:ggml-cpu:0']]);
$held = fn(array $pl) => array_sum(array_map(fn($s) => $s['weights_held'] ?? 0, $pl['stages']));
$onGpu = fn(array $pl) => array_sum(array_map(fn($s) => $s['target'] === "ggml:$gpu" ? $s['weights'] : 0, $pl['stages']));
$before = $p->placement($g, ['x' => $x(1)]);
@$p->compute($g, ['x' => $x(1)]);
$after = $p->placement($g, ['x' => $x(1)]);
printf("weights on the GPU: %s\n", $onGpu($before) > 0 ? 'some' : 'none');
printf("after its run: weights shown held for it: %s; stages on the GPU: %d\n", $held($after) ? sprintf('%.0f MB', $held($after) / 1048576) : 'none', count(array_filter($after['stages'], fn($s) => $s['target'] === "ggml:$gpu")));
printf("a larger input (placed again): its own stages counted as held: %s\n", $held($p->placement($g, ['x' => $x(256)])) > 0 ? 'yes' : 'no');
?>
--EXPECT--
weights on the GPU: some
after its run: weights shown held for it: none; stages on the GPU: 1
a larger input (placed again): its own stages counted as held: no
