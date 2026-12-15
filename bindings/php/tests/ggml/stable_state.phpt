--TEST--
placement (memory round, step 2): a stage's memory is split into what stays between runs (stable: the captured weights, and the state the run writes new
values into: a slot pool, a training step's weights and moments) and what only a run holds (temporary), exactly from the program's shapes and dtypes. Project::placement()
gives each stage's 'stable', 'stable_state' and 'temporary', its report names them
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Tensor, DType};
use Skein\{Graph, Input, MatMul, Project, Mul, Sub, SetRows};
$P = fn() => new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$sum = fn(array $p, string $k) => array_sum(array_column($p['stages'], $k));

// captured weights: stable, whatever the run's inputs and results
$W = Tensor::fromArray(array_fill(0, 64, array_fill(0, 32, 0.5)), DType::Float32);   // 64 x 32 Float32 = 8192 bytes
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [16, 64]), $W)]);
$x = Tensor::fromArray(array_fill(0, 16, array_fill(0, 64, 1.0)), DType::Float32);
$pr = $P(); $pr->compute($g, ['x' => $x]); $p = $pr->placement($g, ['x' => $x]);
echo "weights: stable ", $sum($p, 'stable'), " = ", $sum($p, 'weights'), " + state ", $sum($p, 'stable_state'), "\n";
echo "temporary: ", $sum($p, 'temporary') === $sum($p, 'state') + $sum($p, 'activations') - $sum($p, 'stable_state') ? 'the rest' : 'wrong', "\n";

// a weight passed in and written back in place (an optimizer's update): the input's bytes stay
$w = Tensor::fromArray(array_fill(0, 100, array_fill(0, 50, 1.0)), DType::Float32);   // 20000 bytes
$gr = Tensor::fromArray(array_fill(0, 100, array_fill(0, 50, 0.25)), DType::Float32);
$u = new Graph(['w2' => new Sub(new Input('w', DType::Float32, [100, 50]), new Mul(new Input('g', DType::Float32, [100, 50]), 0.1))]);
$u0 = new Graph(['w2' => new Sub(new Input('w', DType::Float32, [100, 50]), new Mul(new Input('g', DType::Float32, [100, 50]), 0.3))]);   // (a program of its own: a plan keeps the destinations of its last run)
$p = $P()->placement($u0, ['w' => $w, 'g' => $gr]);
echo "results returned: stable_state ", $sum($p, 'stable_state'), "\n";
$pr = $P();
$p = $pr->placement($u, ['w' => $w, 'g' => $gr], ['w2' => $w]);
echo "in place: stable_state ", $sum($p, 'stable_state'), ", state ", $sum($p, 'state'), "\n";

// a slot pool: set_rows into an input
$pool = Tensor::fromArray(array_fill(0, 8, array_fill(0, 16, 0.0)), DType::Float32);   // 8 slots x 16 = 512 bytes
$s = new Graph(['pool2' => new SetRows(new Input('pool', DType::Float32, [8, 16]), new Input('idx', DType::Int64, [2]), new Input('rows', DType::Float32, [2, 16]))]);
$p = $P()->placement($s, ['pool' => $pool, 'rows' => Tensor::fromArray(array_fill(0, 2, array_fill(0, 16, 1.0)), DType::Float32), 'idx' => Tensor::fromArray([1, 5], DType::Int64)]);
echo "pool: stable_state ", $sum($p, 'stable_state'), "\n";
echo "explain: ", preg_match('/\(stable [^,]+, temporary [^)]+\)/', $p['report']) ? 'names stable and temporary' : 'silent', "\n";
?>
--EXPECT--
weights: stable 8192 = 8192 + state 0
temporary: the rest
results returned: stable_state 0
in place: stable_state 20000, state 40000
pool: stable_state 512
explain: names stable and temporary
