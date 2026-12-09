--TEST--
Indexing an Expression: one take node per index
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
function nm($i) { return $i instanceof Tensor ? 'tensor' : ($i->name ?? $i->op->name); }

use Skein\Add;
$t = T(DType::Int32, [3, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
$x = new Input('x', DType::Int32, [3, 2, 2]);
$r = $x[1];
echo $r->dtype->name, shape($r), ' ', $r->op->name, ' ', C($r, ['x' => $t]), C($x[2][1], ['x' => $t]), C($x[0][1][0], ['x' => $t]), ' ', shape($x[2][1]), shape($x[0][0][0]), "\n";
echo C(T(DType::Int32, [3], [5, 6, 7]) + 0, []), "\n";
$e = new Add($t, 0);
echo C($e[2]), C($e[1][1]), "\n";
$s = new Input('s', DType::Float32, [null, 3, null]);
echo shape($s[0]), shape($s[2][1]), C($s[1], ['s' => T(DType::Float32, [2, 3, 2], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])]), "\n";
echo E(fn() => $x[3]), "\n", E(fn() => $x[-1]), "\n", E(fn() => $x['a']), "\n", E(fn() => $x[0][0][0][0]), "\n", E(fn() => $x[0][0][0] [0]), "\n";
echo preg_replace('/^ValueError: take\(\): .*out of (bounds|range).*$/s', 'ValueError: take(): an index out of range', E(fn() => $s[5]->compute(['s' => T(DType::Float32, [2, 3, 2])]))), "\n";   /* (the class; each backend words where it found the index) */
echo var_export(isset($x[1]), true), var_export(isset($x[1.5]), true), var_export(isset($x['a']), true), "\n";
// lazy
echo json_encode(array_map('nm', $x[1]->operands)), json_encode($x[1]->operands[0]->attributes), "\n";
// negative index and offsets of the first axis
$f = new Input('f', DType::Float64, [4]);
echo C($f[3], ['f' => T(DType::Float64, [4], [1, 2, 3, 4])]), shape($f[0]), $f[0]->ndim, "\n";
--EXPECT--
Int32[2,2] Take Int32[[5,6],[7,8]]Int32[11,12]Int323 [2][]
Int32[5,6,7]
Int32[[9,10],[11,12]]Int32[7,8]
[3,?][?]Float32[[7.0,8.0],[9.0,10.0],[11.0,12.0]]
ValueError: Index 3 is out of range for an axis of length 3
ValueError: Index -1 is out of range for an axis of length 3
TypeError: An Expression is indexed by an int along its first axis, or by a Bool mask (Skein\MaskedSelect), string given
Error: Cannot index a 0-d Expression
Error: Cannot index a 0-d Expression
ValueError: take(): an index out of range
truefalsefalse
["x","Constant"][]
Float644.0[]0
