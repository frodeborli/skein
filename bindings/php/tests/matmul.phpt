--TEST--
matmul: NumPy semantics, 1-D operands, batch broadcasting, dtypes, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph};
use Skein\MatMul;

$a = T(DType::Float64, [2, 3], [1, 2, 3, 4, 5, 6]);
$b = T(DType::Float64, [3, 2], [1, 0, 0, 1, 1, 1]);
echo C(new MatMul($a, $b)), "\n";
// 1-D operands
echo C(new MatMul(T(DType::Float64, [3], [1, 2, 3]), T(DType::Float64, [3], [4, 5, 6]))), C(new MatMul(T(DType::Float64, [3], [1, 2, 3]), $b)), C(new MatMul($a, T(DType::Float64, [3], [1, 0, 1]))), "\n";
// batches and broadcasting
$x = T(DType::Int32, [2, 1, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]);
$y = T(DType::Int32, [3, 2, 2], [1, 0, 0, 1, 2, 0, 0, 2, 1, 1, 1, 1]);
$r = new MatMul($x, $y);
echo shape($r), ' ', C($r), "\n";
echo C(new MatMul(T(DType::Int32, [2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]), T(DType::Int32, [2, 2], [1, 1, 1, 1]))), "\n";
echo C(new MatMul(T(DType::Int32, [2, 2], [1, 1, 1, 1]), T(DType::Int32, [2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]))), "\n";
echo C(new MatMul(T(DType::Int32, [2], [1, 1]), T(DType::Int32, [2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]))), C(new MatMul(T(DType::Int32, [2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]), T(DType::Int32, [2], [1, 1]))), "\n";
// promotion, wrap, empty inner dimension
echo C(new MatMul(T(DType::Int8, [1, 2], [100, 100]), T(DType::Int8, [2, 1], [2, 2]))), C(new MatMul(T(DType::Int8, [1, 2], [1, 2]), T(DType::Float32, [2, 1], [0.5, 0.25]))), C(new MatMul(T(DType::UInt8, [1, 1], [200]), T(DType::UInt8, [1, 1], [2]))), "\n";
echo C(new MatMul(T(DType::Float32, [2, 0]), T(DType::Float32, [0, 3]))), C(new MatMul(T(DType::Float32, [0, 2]), T(DType::Float32, [2, 3]))), "\n";
echo C(new MatMul(T(DType::Complex128, [1, 2], [[1.0, 1.0], [0.0, 2.0]]), T(DType::Complex128, [2, 1], [[2.0, 0.0], [1.0, 1.0]]))), "\n";
echo shape(new MatMul($a, $b)), shape(new MatMul(T(DType::Int8, [4]), T(DType::Int8, [4]))), shape(new MatMul(T(DType::Int8, [5, 1, 4, 3]), T(DType::Int8, [6, 3, 2]))), "\n";
echo E(fn() => new MatMul($a, $a)), "\n", E(fn() => new MatMul(T(DType::Int8, []), $a)), "\n", E(fn() => new MatMul($a, 2)), "\n", E(fn() => new MatMul(T(DType::Bool, [2, 2]), T(DType::Bool, [2, 2]))), "\n", E(fn() => new MatMul(T(DType::Int8, [2, 3, 2]), T(DType::Int8, [3, 2, 2]))), "\n";
--EXPECT--
Float64[[4.0,5.0],[10.0,11.0]]
Float6432.0Float64[4.0,5.0]Float64[4.0,10.0]
[2,3,2,2] Int32[[[[1,2],[3,4]],[[2,4],[6,8]],[[3,3],[7,7]]],[[[5,6],[7,8]],[[10,12],[14,16]],[[11,11],[15,15]]]]
Int32[[[3,3],[7,7]],[[11,11],[15,15]]]
Int32[[[4,6],[4,6]],[[12,14],[12,14]]]
Int32[[4,6],[12,14]]Int32[[3,7],[11,15]]
Int8[[-112]]Float32[[1.0]]UInt8[[144]]
Float32[[0.0,0.0,0.0],[0.0,0.0,0.0]]Float32[]
Complex128[[[0.0,4.0]]]
[2,2][][5,6,4,2]
ValueError: matmul(): shapes [2, 3] and [2, 3] do not match (3 vs 2)
ValueError: matmul() does not accept 0-d operands
TypeError: Skein\MatMul::__construct(): Argument #2 ($b) must be of type Buffers\TensorAggregate|string|null, int given
TypeError: matmul() is not defined for bool tensors; cast() them to a number first (cast($x, DType::Float32))
ValueError: Shapes [2] and [3] cannot be broadcast together
