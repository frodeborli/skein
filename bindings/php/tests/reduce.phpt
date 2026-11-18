--TEST--
Reductions: sum, max, prod; axes, keepdims, accumulation dtypes, empty tensors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Max, Prod, Sum};

$x = T(DType::Int32, [2, 3], [1, 2, 3, 4, 5, 6]);
echo C(new Sum($x)), C(new Sum($x, 0)), C(new Sum($x, 1)), C(new Sum($x, -1)), C(new Sum($x, [0, 1])), C(new Sum($x, 1, true)), C(new Sum($x, null, true)), C(new Sum($x, [])), "\n";
echo C(new Prod($x)), C(new Prod($x, 0)), C(new Max($x)), C(new Max($x, 1)), C(new Max($x, 0, true)), "\n";
// accumulation dtypes
echo C(new Sum(T(DType::Int8, [3], [100, 100, 100]))), C(new Sum(T(DType::UInt8, [3], [200, 200, 200]))), C(new Sum(T(DType::Bool, [3], [true, true, false]))), C(new Prod(T(DType::UInt8, [2], [200, 200]))), "\n";
echo C(new Sum(T(DType::Float32, [2], [1.5, 2.25]))), C(new Sum(T(DType::Float16, [3], [1.0, 2.0, 3.0]))), C(new Prod(T(DType::BFloat16, [2], [2.0, 3.0]))), C(new Sum(T(DType::Complex64, [2], [[1.0, 2.0], [3.0, 4.0]]))), C(new Prod(T(DType::Complex128, [2], [[1.0, 2.0], [3.0, 4.0]]))), "\n";
echo C(new Max(T(DType::Float64, [3], [1.0, NAN, 3.0]))), C(new Max(T(DType::Float64, [3], [-INF, -5.0, -2.0]))), C(new Max(T(DType::UInt8, [3], [1, 255, 3]))), C(new Max(T(DType::Int64, [2], [-5, -3]))), C(new Max(T(DType::Bool, [2], [false, true]))), "\n";
// empty
echo C(new Sum(T(DType::Float32, [0]))), C(new Prod(T(DType::Int8, [0]))), C(new Sum(T(DType::Int8, [0, 3]), 0)), C(new Sum(T(DType::Int8, [0, 3]), 1)), C(new Max(T(DType::Int8, [0, 3]), 1)), "\n";
echo E(fn() => new Max(T(DType::Int8, [0, 3]), 0)), "\n", E(fn() => new Max(T(DType::Int8, [0]))), "\n";
// 0-d
echo C(new Sum(T(DType::Int8, [], [5]))), C(new Sum(T(DType::Int8, [], [5]), null, true)), C(new Max(T(DType::Float32, [], [2.5]))), "\n";
// attributes and shapes
$e = new Sum(T(DType::Float32, [2, 3, 4]), [0, 2], true);
echo json_encode($e->attributes), shape($e), $e->dtype->name, " ", shape(new Sum(T(DType::Float32, [2, 3, 4]), -2)), "\n";
echo E(fn() => new Sum($x, 2)), "\n", E(fn() => new Sum($x, [0, 0])), "\n", E(fn() => new Sum($x, [0, -2])), "\n", E(fn() => new Max(T(DType::Complex64, [1]))), "\n", E(fn() => new Sum($x, 'a')), "\n", E(fn() => new Sum($x, [1.5])), "\n";
// 4-D keepdims and negative axes
$y = T(DType::Int64, [2, 2, 2], [1, 2, 3, 4, 5, 6, 7, 8]);
echo C(new Sum($y, [-1, 0])), C(new Sum($y, [2, 0], true)), C(new Prod($y, 1)), C(new Max($y, [0, 1, 2])), "\n";
--EXPECT--
Int6421Int64[5,7,9]Int64[6,15]Int64[6,15]Int6421Int64[[6],[15]]Int64[[21]]Int64[[1,2,3],[4,5,6]]
Int64720Int64[4,10,18]Int326Int32[3,6]Int32[[4,5,6]]
Int64300UInt64600Int642UInt6440000
Float323.75Float166.0BFloat166.0Complex64[4.0,6.0]Complex128[-5.0,10.0]
Float64"NaN"Float64-2.0UInt8255Int64-3Booltrue
Float320.0Int641Int64[0,0,0]Int64[]Int8[]
ValueError: max(): zero-size tensor to a reduction that has no identity
ValueError: max(): zero-size tensor to a reduction that has no identity
Int645Int645Float322.5
{"axis":[0,2],"keepdims":true}[1,3,1]Float32 [2,4]
ValueError: Skein\Sum::__construct(): Argument #2 ($axis) axis 2 is out of bounds for a tensor of 2 dimensions
ValueError: Skein\Sum::__construct(): Argument #2 ($axis) contains axis 0 twice
ValueError: Skein\Sum::__construct(): Argument #2 ($axis) contains axis 0 twice
TypeError: max() is not defined for complex tensors: they have no order; use the magnitude, sqrt(re*re + im*im), first
TypeError: Skein\Sum::__construct(): Argument #2 ($axis) must be of type array|int|null, string given
TypeError: Skein\Sum::__construct(): Argument #2 ($axis) must be a list of ints, float given in $axis
Int64[14,22]Int64[[[14],[22]]]Int64[[3,8],[35,48]]Int648
