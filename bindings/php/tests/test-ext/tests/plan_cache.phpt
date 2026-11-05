--TEST--
Plan caching: by structure, never by the values of captured tensors or scalars
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{add, mul, sum, reshape, cast};

// every backend compile() is counted: plans are cached by structure, never by the values of captured tensors
function st() { $s = bgt_stats(); return "compiles={$s['compiles']} runs={$s['runs']}"; }
$be = fn($e) => (new Graph(['y' => $e]))->withBackend('test');
$build = fn($data) => add(mul(T(DType::Float64, [3], $data), 2), 1);
echo st(), "\n";
$g1 = $be($build([1, 2, 3]));
$g1->compute([]);
echo 'first graph: ', st(), "\n";
$g1->compute([]); $g1->compute([]);
echo 'same graph again: ', st(), "\n";
// a new expression of the same structure around other data: another Graph object, a plan found by structure
$g2 = $be($build([7, 8, 9]));
$g2->compute([]);
echo 'same structure, new data: ', st(), "\n";
// a different structure compiles
$be(add(mul(T(DType::Float64, [3], [1, 2, 3]), 3), 1))->compute([]);
echo 'other scalar value: ', st(), "\n";
$be(add(mul(T(DType::Float64, [4], [1, 2, 3, 4]), 2), 1))->compute([]);
echo 'other shape: ', st(), "\n";
$be(add(mul(T(DType::Float32, [3], [1, 2, 3]), 2), 1))->compute([]);
echo 'other dtype: ', st(), "\n";
$be(mul(add(T(DType::Float64, [3], [1, 2, 3]), 2), 1))->compute([]);
echo 'other operations: ', st(), "\n";
$be(add(mul(T(DType::Float64, [3], [1, 2, 3]), 2), 1))->compute([]);
echo 'the first structure again: ', st(), "\n";
// sharing is part of the structure
$t1 = T(DType::Float64, [3], [1, 2, 3]); $t2 = T(DType::Float64, [3], [1, 2, 3]);
$be(add($t1, $t1))->compute([]);
echo 'add(t, t): ', st(), ' ', json_encode([bgt_stats()['nparams']]), "\n";
$be(add($t1, $t2))->compute([]);
echo 'add(t1, t2): ', st(), ' ', json_encode([bgt_stats()['nparams']]), "\n";
$be(add($t2, $t1))->compute([]);
echo 'add(t2, t1): ', st(), "\n";
// inputs: other values, same plan; a Graph keeps its plan per set of requested outputs
$x = new Input('x', DType::Float64, [3]);
$gi = new Graph(['a' => add($x, 1), 'b' => mul($x, 2)]);
$gb = $gi->withBackend('test');
$before = bgt_stats()['compiles'];
$gb->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
$gb->compute(['x' => T(DType::Float64, [3], [4, 5, 6])]);
$gb->compute(['x' => T(DType::Float64, [3], [7, 8, 9])], 'a');
$gb->compute(['x' => T(DType::Float64, [3], [7, 8, 9])], 'a');
$gb->compute(['x' => T(DType::Float64, [3], [7, 8, 9])], 'b', 'a');
$gb->compute(['x' => T(DType::Float64, [3], [7, 8, 9])]);
echo 'inputs: compiles +', bgt_stats()['compiles'] - $before, ' (all outputs, a, b+a)', "\n";
// shared nodes are one step: the program has each node once
$shared = mul($x, $x);
$gs = (new Graph(['p' => add($shared, 1), 'q' => add($shared, 2)]))->withBackend('test');
$gs->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
$s = bgt_stats();
echo 'steps: ', $s['nsteps'], ' (x, mul, 1, add, 2, add)', "\n";
$gs->compute(['x' => T(DType::Float64, [3], [1, 2, 3])], 'q');
$s = bgt_stats();
echo 'steps for q alone: ', $s['nsteps'], "\n";
// Expression::compute caches too (on the default backend: the reference; count with the test backend through the INI setting)
ini_set('skein.backend', 'test');
$e = add($x, 5);
$c0 = bgt_stats()['compiles'];
$e->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
$e->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
add($x, 5)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
add($x, 6)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
echo 'Expression::compute: compiles +', bgt_stats()['compiles'] - $c0, ' (add 5 and add 6 share a plan: the scalar is a run-time value)', "\n";
// the declared input dtype and shape are part of the structure
$c0 = bgt_stats()['compiles'];
add(new Input('x', DType::Float64, [3]), 5)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
add(new Input('x', DType::Float64, [null]), 5)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
add(new Input('x', DType::Float64, [3]), 5)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
add(new Input('x'), 5)->compute(['x' => T(DType::Float64, [3], [1, 2, 3])]);
echo 'declarations: compiles +', bgt_stats()['compiles'] - $c0, "\n";
ini_set('skein.backend', '');
// scalar operands are run-time parameters, like captured tensors: one plan for every value
$xs = new Input('x', DType::Float32, [2]);
$tx = T(DType::Float32, [2], [1, 2]);
$c0 = bgt_stats()['compiles'];
$g = (new Graph(['y' => mul($xs, 0)]))->withBackend('test');
for ($i = 0; $i < 1000; $i++) {
    (new Graph(['y' => mul($xs, $i)]))->withBackend('test')->compute(['x' => $tx]);
}
echo 'a new Graph for each of 1000 int scalars: compiles +', bgt_stats()['compiles'] - $c0, "\n";
for ($i = 0; $i < 1000; $i++) {
    (new Graph(['y' => add(mul($xs, $i / 7), $i % 3 === 0 ? 1 : 2.5)]))->withBackend('test')->compute(['x' => $tx]);
}
echo 'floats and ints, two scalars: compiles +', bgt_stats()['compiles'] - $c0, ' (one more structure: add)', "\n";
ini_set('skein.backend', 'test');
$c1 = bgt_stats()['compiles'];
for ($i = 0; $i < 1000; $i++) { ($xs * $i)->compute(['x' => $tx]); ($xs + 0.5 * $i)->compute(['x' => $tx]); }
echo 'operators with 2000 scalar values: compiles +', bgt_stats()['compiles'] - $c1, "\n";
ini_set('skein.backend', '');
// the values do arrive: the reference backend, one plan
$e = fn($k) => add(mul($xs, $k), $k)->compute(['x' => $tx]);
echo S($e(2)), S($e(3)), S($e(0.5)), "\n";
// the structure still differs when the scalar's dtype differs
$c2 = bgt_stats()['compiles'];
$gi = fn($dt, $k) => (new Graph(['y' => mul(new Input('x', $dt, [2]), $k)]))->withBackend('test')->compute(['x' => T($dt, [2], [1, 2])]);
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
Expression::compute: compiles +0 (add 5 and add 6 share a plan: the scalar is a run-time value)
declarations: compiles +2
a new Graph for each of 1000 int scalars: compiles +1
floats and ints, two scalars: compiles +2 (one more structure: add)
operators with 2000 scalar values: compiles +1
Float32[4.0,6.0]Float32[6.0,9.0]Float32[1.0,1.5]
by dtype: compiles +2 (Int8 and Int16; Float32 was compiled before)
