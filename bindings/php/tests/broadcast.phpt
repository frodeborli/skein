--TEST--
Broadcasting of elementwise operations and where()
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Less, Maximum, Where};

$a = T(DType::Int32, [2, 3], [1, 2, 3, 4, 5, 6]);
$col = T(DType::Int32, [2, 1], [10, 20]);
$row = T(DType::Int32, [3], [100, 200, 300]);
$s = T(DType::Int32, [], [7]);
echo C(new Add($a, $col)), C(new Add($a, $row)), C(new Add($col, $row)), C(new Add($a, $s)), C(new Add($s, $s)), "\n";
echo C(new Add(T(DType::Int32, [1, 1, 3], [1, 2, 3]), T(DType::Int32, [2, 1, 1], [10, 20]))), "\n";
echo C(new Add(T(DType::Int32, [0, 3]), $row)), C(new Add(T(DType::Int32, [3, 0]), T(DType::Int32, [1, 1], [1]))), C(new Add(T(DType::Int32, [0]), $s)), "\n";
echo shape(new Add($col, $row)), shape(new Add($s, $a)), shape(new Add(T(DType::Int8, [5, 1, 4, 1]), T(DType::Int8, [3, 1, 2]))), shape(new Where(T(DType::Bool, [2, 1]), $row, $s)), "\n";
echo C(new Where(T(DType::Bool, [2, 1], [true, false]), $row, T(DType::Int32, [2, 3], [1, 2, 3, 4, 5, 6]))), "\n";
echo C(new Less($col, $row)), C(new Maximum($col, $row)), "\n";
echo E(fn() => new Add($a, T(DType::Int32, [2], [1, 2]))), "\n", E(fn() => new Add($a, T(DType::Int32, [4]))), "\n", E(fn() => new Where(T(DType::Bool, [2]), $a, $a)), "\n", E(fn() => new Add(T(DType::Int8, [2, 3]), T(DType::Int8, [3, 2]))), "\n";
// 8 dimensions at most
echo shape(new Add(T(DType::Int8, [1, 1, 1, 1, 1, 1, 1, 2]), T(DType::Int8, [2, 1, 1, 1, 1, 1, 1, 1]))), "\n";
--EXPECT--
Int32[[11,12,13],[24,25,26]]Int32[[101,202,303],[104,205,306]]Int32[[110,210,310],[120,220,320]]Int32[[8,9,10],[11,12,13]]Int3214
Int32[[[11,12,13]],[[21,22,23]]]
Int32[]Int32[[],[],[]]Int32[]
[2,3][2,3][5,3,4,2][2,3]
Int32[[100,200,300],[4,5,6]]
Bool[[true,true,true],[true,true,true]]Int32[[100,200,300],[100,200,300]]
ValueError: Shapes [2, 3] and [2] cannot be broadcast together
ValueError: Shapes [2, 3] and [4] cannot be broadcast together
ValueError: Shapes [2] and [2, 3] cannot be broadcast together
ValueError: Shapes [2, 3] and [3, 2] cannot be broadcast together
[2,1,1,1,1,1,1,2]
