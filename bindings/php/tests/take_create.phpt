--TEST--
take, full and arange
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph};
use function Skein\{take, full, arange, cast, add};

$x = T(DType::Int32, [2, 3], [10, 11, 12, 20, 21, 22]);
echo C(take($x, T(DType::Int64, [2], [1, 0]))), C(take($x, T(DType::Int8, [2], [2, -1]), 1)), C(take($x, T(DType::UInt8, [2, 2], [0, 1, 1, 0]), -1)), "\n";
echo C(take($x, 1)), C(take($x, T(DType::Int32, [], [2]), 1)), C(take(T(DType::Int32, [4], [5, 6, 7, 8]), T(DType::Int32, [0]))), C(take($x, T(DType::Int32, [1, 1], [0]), 1)), "\n";
echo shape(take(T(DType::Int8, [2, 3, 4]), T(DType::Int8, [5, 6]), 1)), shape(take(T(DType::Int8, [2, 3, 4]), 1, 2)), shape(take(T(DType::Int8, [2, 3, 4]), T(DType::Int8, [7]), -3)), "\n";
echo E(fn() => take($x, T(DType::Int32, [1], [2]))->compute()), "\n", E(fn() => take($x, T(DType::Int32, [1], [-3]), 1)->compute()), "\n";
echo E(fn() => take($x, T(DType::Float32, [1], [1]))), "\n", E(fn() => take($x, 1, 2)), "\n", E(fn() => take(T(DType::Int8, []), 0)), "\n";
// full
echo C(full([2, 2], 7)), C(full([], 1.5)), C(full([2], true)), C(full([1, 2], 3, DType::Int8)), C(full([2], 3, DType::Float16)), C(full([0, 2], 1)), E(fn() => full([1], 300, DType::UInt8)), E(fn() => full([1], -1, DType::UInt8)), C(full([1], 255, DType::UInt8)), "\n";
echo E(fn() => full([2], 1.5, DType::Int32)), "\n", E(fn() => full([2], 2, DType::Bool)), "\n", E(fn() => full([-1], 2)), "\n", E(fn() => full(['a'], 2)), "\n";
// arange
echo C(arange(5)), C(arange(2, 5)), C(arange(1, 10, 3)), C(arange(5, 0, -2)), C(arange(0, 1, 0.25)), C(arange(3, null, 1, DType::Float32)), C(arange(2, 8, 2, DType::UInt8)), C(arange(0.0, 1.0, 0.5, DType::Float16)), C(arange(5, 5)), C(arange(5, 0)), "\n";
echo E(fn() => arange(0, 5, 0)), "\n", E(fn() => arange(0.5, 3, 1, DType::Int32)), "\n", E(fn() => arange(3, null, 1, DType::Bool)), "\n", E(fn() => arange(0, NAN)), "\n", E(fn() => arange('a')), "\n";
// they are expressions with attributes
$e = arange(2, 10, 4);
echo $e->op->name, json_encode($e->attributes), shape($e), $e->dtype->name, ' ', json_encode(full([2], 7)->attributes), "\n";
echo C(add(arange(3), full([3], 10))), C(add(T(DType::Float32, [3], [1, 2, 3]), arange(3))), "\n";
--EXPECT--
Int32[[20,21,22],[10,11,12]]Int32[[12,12],[22,22]]Int32[[[10,11],[11,10]],[[20,21],[21,20]]]
Int32[20,21,22]Int32[12,22]Int32[]Int32[[[10]],[[20]]]
[2,5,6,4][2,3][7,3,4]
ValueError: take(): index 2 is out of bounds for axis 0 with size 2
Int32[[10],[20]]
TypeError: take(): the indices must be integers, got Float32; cast() them to Int64 (cast($i, DType::Int64))
ValueError: Skein\take(): Argument #3 ($axis) axis 2 is out of bounds for a tensor of 2 dimensions
ValueError: take() does not accept a 0-d tensor
Int64[[7,7],[7,7]]Float641.5Bool[true,true]Int8[[3,3]]Float16[3.0,3.0]Int64[]ValueError: Skein\full(): Argument #2 ($value) 300 is out of range for UInt8; cast() the tensor firstValueError: Skein\full(): Argument #2 ($value) -1 is out of range for UInt8; cast() the tensor firstUInt8[255]
TypeError: Skein\full(): Argument #2 ($value) the float value does not fit a Int32 tensor; use cast()
TypeError: Skein\full(): Argument #2 ($value) a bool tensor can only hold bool values
ValueError: Skein\full(): Argument #1 ($shape) must not contain -1
TypeError: Skein\full(): Argument #1 ($shape) must be a list of ints and 0-d integer tensors, string given
Int64[0,1,2,3,4]Int64[2,3,4]Int64[1,4,7]Int64[5,3,1]Float64[0.0,0.25,0.5,0.75]Float32[0.0,1.0,2.0]UInt8[2,4,6]Float16[0.0,0.5]Int64[]Int64[]
ValueError: Skein\arange(): Argument #3 ($step) must not be zero
TypeError: Skein\arange(): Argument #4 ($dtype) cannot be an integer type when an argument is a float
TypeError: Skein\arange(): Argument #4 ($dtype) must be an integer or floating point type
ValueError: The length of the range is not finite or too large
TypeError: Skein\arange(): Argument #1 ($start) must be of type int|float|Tensor|Expression, string given
Arange{"start":2,"stop":10,"step":4}[2]Int64 {"shape":[2],"value":7}
Int64[10,11,12]Float32[1.0,3.0,5.0]
