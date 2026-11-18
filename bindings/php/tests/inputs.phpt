--TEST--
compute(): validation of the inputs, strided views, results do not alias
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Mul, Sum};

$x = new Input('x', DType::Float32, [null, 3]);
$e = new Add($x, 1);
echo E(fn() => $e->compute()), "\n", E(fn() => $e->compute([])), "\n", E(fn() => $e->compute(['y' => T(DType::Float32, [2, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float64, [2, 3])])), "\n", E(fn() => $e->compute(['x' => T(DType::Float32, [2, 4])])), "\n", E(fn() => $e->compute(['x' => T(DType::Float32, [3])])), "\n", E(fn() => $e->compute(['x' => T(DType::Float32, [2, 3, 1])])), "\n", E(fn() => $e->compute(['x' => 5])), "\n", E(fn() => $e->compute(['x' => [1, 2, 3]])), "\n", E(fn() => $e->compute(['x' => $e])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [0, 3])])), E(fn() => $e->compute(['x' => T(DType::Float32, [1, 3], [1, 2, 3])])), "\n";
// extra bindings of unknown names are errors; an expression without inputs takes none
$c = new Add(T(DType::Int8, [1], [1]), 2);
echo E(fn() => $c->compute()), ' ', E(fn() => $c->compute(['x' => T(DType::Int8, [1])])), "\n";
// the Input declared nothing
$free = new Input('f');
echo E(fn() => (new Mul($free, 2))->compute(['f' => T(DType::Int16, [2], [3, 4])])), E(fn() => (new Mul($free, 2))->compute(['f' => T(DType::Float16, [2, 2], [1, 2, 3, 4])])), "\n";
// inputs on strided views and views with an offset are read through their strides
$buf = new Buffer(40);
$v = $buf->view(DType::Int32, 10);
for ($i = 0; $i < 10; $i++) $v[$i] = $i;
$s = $buf->view(DType::Int32, [2, 3], [4, 1], 4);
$in = new Input('s', DType::Int32, [2, 3]);
echo S($s), ' ', C(new Mul($in, 2), ['s' => $s]), ' ', C(new Sum($in, 0), ['s' => $s]), "\n";
// the input is not modified, and the result does not share its memory
$r = (new Mul($in, 1))->compute(['s' => $s]);
$r[0][0] = 99;
echo S($s), "\n";
// pending buffers and non-host memory
$x2 = new Input('x', DType::Int32, [2]);
echo E(fn() => ($x2 + 1)->compute(['x' => T(DType::Int32, [2], [1, 2])])), "\n";
--EXPECT--
ValueError: Missing input 'x'
ValueError: Missing input 'x'
ValueError: Unknown input 'y'
ValueError: Input 'x' must be Float32, got Float64
ValueError: Input 'x' must have shape [?, 3], got [2, 4]
ValueError: Input 'x' must have shape [?, 3], got [3]
ValueError: Input 'x' must have shape [?, 3], got [2, 3, 1]
ValueError: Input 'x' must have shape [?, 3], got []
TypeError: Input 'x' must be a Buffers\Tensor, array given
TypeError: Input 'x' must be a Buffers\Tensor, Skein\Add given
Float32[]Float32[[2.0,3.0,4.0]]
Int8[3] ValueError: Unknown input 'x'
Int16[6,8]Float16[[2.0,4.0],[6.0,8.0]]
Int32[[1,2,3],[5,6,7]] Int32[[2,4,6],[10,12,14]] Int64[6,8,10]
Int32[[1,2,3],[5,6,7]]
Int32[2,3]
