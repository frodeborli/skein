--TEST--
Plan caching: by structure, never by the values of captured tensors or scalars
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Mul};

// every backend compile() is counted: plans are cached by structure, never by the values of captured tensors
function st() { $s = bgt_stats(); return "compiles={$s['compiles']} runs={$s['runs']}"; }
$pt = new Skein\Project(backend: 'test');
$be = fn($e) => new Graph(['y' => $e]);
$build = fn($data) => new Add(new Mul(T(DType::Float64, [3], $data), 2), 1);
echo st(), "\n";
$g1 = $be($build([1, 2, 3]));
$pt->compute($g1, []);
echo 'first graph: ', st(), "\n";
$pt->compute($g1, []); $pt->compute($g1, []);
echo 'same graph again: ', st(), "\n";
// a new expression of the same structure around other data: another Graph object, a plan found by structure
$g2 = $be($build([7, 8, 9]));
$pt->compute($g2, []);
echo 'same structure, new data: ', st(), "\n";
// a different structure compiles
$pt->compute($be(new Add(new Mul(T(DType::Float64, [3], [1, 2, 3]), 3), 1)), []);
echo 'other scalar value: ', st(), "\n";
$pt->compute($be(new Add(new Mul(T(DType::Float64, [4], [1, 2, 3, 4]), 2), 1)), []);
echo 'other shape: ', st(), "\n";
$pt->compute($be(new Add(new Mul(T(DType::Float32, [3], [1, 2, 3]), 2), 1)), []);
echo 'other dtype: ', st(), "\n";
$pt->compute($be(new Mul(new Add(T(DType::Float64, [3], [1, 2, 3]), 2), 1)), []);
echo 'other operations: ', st(), "\n";
$pt->compute($be(new Add(new Mul(T(DType::Float64, [3], [1, 2, 3]), 2), 1)), []);
echo 'the first structure again: ', st(), "\n";
// sharing is part of the structure
$t1 = T(DType::Float64, [3], [1, 2, 3]); $t2 = T(DType::Float64, [3], [1, 2, 3]);
$pt->compute($be(new Add($t1, $t1)), []);
echo 'add(t, t): ', st(), ' ', json_encode([bgt_stats()['nparams']]), "\n";
$pt->compute($be(new Add($t1, $t2)), []);
echo 'add(t1, t2): ', st(), ' ', json_encode([bgt_stats()['nparams']]), "\n";
$pt->compute($be(new Add($t2, $t1)), []);
echo 'add(t2, t1): ', st(), "\n";
// inputs: other values, same plan; a Graph keeps its plan per set of requested outputs
$x = new Input('x', DType::Float64, [3]);
$gi = new Graph(['a' => new Add($x, 1), 'b' => new Mul($x, 2)]);
$before = bgt_stats()['compiles'];
$pt->compute($gi, ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute($gi, ['x' => T(DType::Float64, [3], [4, 5, 6])]);
$pt->compute($gi, ['x' => T(DType::Float64, [3], [7, 8, 9])], 'a');
$pt->compute($gi, ['x' => T(DType::Float64, [3], [7, 8, 9])], 'a');
$pt->compute($gi, ['x' => T(DType::Float64, [3], [7, 8, 9])], 'b', 'a');
$pt->compute($gi, ['x' => T(DType::Float64, [3], [7, 8, 9])]);
echo 'inputs: compiles +', bgt_stats()['compiles'] - $before, ' (all outputs, a, b+a)', "\n";
// shared nodes are one step: the program has each node once
$shared = new Mul($x, $x);
$gs = new Graph(['p' => new Add($shared, 1), 'q' => new Add($shared, 2)]);
$pt->compute($gs, ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$s = bgt_stats();
echo 'steps: ', $s['nsteps'], ' (x, mul, 1, add, 2, add)', "\n";
$pt->compute($gs, ['x' => T(DType::Float64, [3], [1, 2, 3])], 'q');
$s = bgt_stats();
echo 'steps for q alone: ', $s['nsteps'], "\n";
// computing an Expression caches too (count with the test backend)
$e = new Add($x, 5);
$c0 = bgt_stats()['compiles'];
$pt->compute($e, ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute($e, ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute(new Add($x, 5), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute(new Add($x, 6), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
echo 'Project::compute() of an Expression: compiles +', bgt_stats()['compiles'] - $c0, ' (add 5 and add 6 share a plan: the scalar is a run-time value)', "\n";
// the declared input dtype and shape are part of the structure
$c0 = bgt_stats()['compiles'];
$pt->compute(new Add(new Input('x', DType::Float64, [3]), 5), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute(new Add(new Input('x', DType::Float64, [null]), 5), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute(new Add(new Input('x', DType::Float64, [3]), 5), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
$pt->compute(new Add(new Input('x'), 5), ['x' => T(DType::Float64, [3], [1, 2, 3])]);
echo 'declarations: compiles +', bgt_stats()['compiles'] - $c0, "\n";
// scalar operands are run-time parameters, like captured tensors: one plan for every value
$xs = new Input('x', DType::Float32, [2]);
$tx = T(DType::Float32, [2], [1, 2]);
$c0 = bgt_stats()['compiles'];
for ($i = 0; $i < 1000; $i++) {
    $pt->compute(new Graph(['y' => new Mul($xs, $i)]), ['x' => $tx]);
}
echo 'a new Graph for each of 1000 int scalars: compiles +', bgt_stats()['compiles'] - $c0, "\n";
for ($i = 0; $i < 1000; $i++) {
    $pt->compute(new Graph(['y' => new Add(new Mul($xs, $i / 7), $i % 3 === 0 ? 1 : 2.5)]), ['x' => $tx]);
}
echo 'floats and ints, two scalars: compiles +', bgt_stats()['compiles'] - $c0, ' (one more structure: add)', "\n";
$c1 = bgt_stats()['compiles'];
for ($i = 0; $i < 1000; $i++) { $pt->compute($xs * $i, ['x' => $tx]); $pt->compute($xs + 0.5 * $i, ['x' => $tx]); }
echo 'operators with 2000 scalar values: compiles +', bgt_stats()['compiles'] - $c1, "\n";
// the values do arrive: the reference backend, one plan
$e = fn($k) => (new Add(new Mul($xs, $k), $k))->compute(['x' => $tx]);
echo S($e(2)), S($e(3)), S($e(0.5)), "\n";
// the structure still differs when the scalar's dtype differs
$c2 = bgt_stats()['compiles'];
$gi = fn($dt, $k) => $pt->compute(new Graph(['y' => new Mul(new Input('x', $dt, [2]), $k)]), ['x' => T($dt, [2], [1, 2])]);
$gi(DType::Int8, 3); $gi(DType::Int8, 4); $gi(DType::Int16, 3); $gi(DType::Float32, 3); $gi(DType::Float32, 3.5);
echo 'by dtype: compiles +', bgt_stats()['compiles'] - $c2, ' (Int8 and Int16; Float32 was compiled before)', "\n";
--EXPECT--
compiles=0 runs=0
first graph: compiles=1 runs=1
same graph again: compiles=1 runs=3
same structure, new data: compiles=1 runs=4
other scalar value: compiles=1 runs=5
other shape: compiles=2 runs=6
other dtype: compiles=3 runs=7
other operations: compiles=4 runs=8
the first structure again: compiles=4 runs=9
add(t, t): compiles=5 runs=10 [1]
add(t1, t2): compiles=6 runs=11 [2]
add(t2, t1): compiles=6 runs=12
inputs: compiles +3 (all outputs, a, b+a)
steps: 6 (x, mul, 1, add, 2, add)
steps for q alone: 4
Project::compute() of an Expression: compiles +0 (add 5 and add 6 share a plan: the scalar is a run-time value)
declarations: compiles +1
a new Graph for each of 1000 int scalars: compiles +1
floats and ints, two scalars: compiles +2 (one more structure: add)
operators with 2000 scalar values: compiles +1
Float32[4.0,6.0]Float32[6.0,9.0]Float32[1.0,1.5]
by dtype: compiles +2 (Int8 and Int16; Float32 was compiled before)
