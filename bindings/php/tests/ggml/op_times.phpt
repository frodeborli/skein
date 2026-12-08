--TEST--
ggml: (archs round 11) SKEIN_GGML_OP_TIMES=1: a plan computes node by node and backend_info's run_op_times names the costliest nodes by the Skein operation that made them ("matmul > MUL_MAT f32"), with their count and time; the results are the same
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_GGML_OP_TIMES=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [3, 8]), new Input('w', DType::Float32, [8, 4]))]);
$F = fn(array $v, array $s) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$in = ['x' => $F(range(-11, 12), [3, 8]), 'w' => $F(array_map(fn($i) => sin($i), range(0, 31)), [8, 4])];
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
for ($i = 0; $i < 3; $i++) $y = $p->compute($g, $in)[0];
$want = (new Project(backend: 'reference'))->compute($g, $in)[0]->toArray();
$ok = true;
foreach ($y->toArray() as $r => $row) foreach ($row as $c => $v) $ok = $ok && abs($v - $want[$r][$c]) < 1e-4;
echo 'results: ', $ok ? 'as the reference' : 'differ', "\n";
$t = $p->stats($g)['plans'][0]['backend_info']['run_op_times'] ?? [];
$by = array_column($t, null, 0);
echo 'matmul: ', isset($by['matmul > MUL_MAT f32']) ? 'counted ' . $by['matmul > MUL_MAT f32'][1] . ' nodes in 3 runs' : 'missing ' . json_encode($t), "\n";
echo 'time: ', ($by['matmul > MUL_MAT f32'][2] ?? 0) > 0 ? 'positive' : 'zero', "\n";
?>
--EXPECT--
results: as the reference
matmul: counted 3 nodes in 3 runs
time: positive
