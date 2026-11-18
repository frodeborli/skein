--TEST--
Python scalars are weak: they take the dtype of the tensor (out-of-range scalars are errors, float scalars, two scalars)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Add, Mul, BitwiseAnd, BitwiseOr, Equal, Less, Div, Pow, Maximum, Remainder, FloorDivide, Where, Neg, UpdateSlice, Sum, Pad, Full};

// Python scalars are weak: they take the dtype of the tensor
$i8 = T(DType::Int8, [3], [1, 2, 127]);
$u8 = T(DType::UInt8, [3], [1, 2, 255]);
$f32 = T(DType::Float32, [3], [1, 2, 3]);
$f16 = T(DType::Float16, [2], [1, 2]);
$b = T(DType::Bool, [2], [true, false]);
echo C(new Add($i8, 1)), "\n";                 // wraps in Int8
echo E(fn() => new Add($i8, 200)), "\n";      // an int scalar outside the range of the dtype it adopts is an error
echo E(fn() => new Add($u8, -1)), "\n", E(fn() => new Add($u8, 256)), " ", C(new Add($u8, 255)), C(new Add($i8, -128)), C(new Add($i8, 127)), "\n";
echo C(new Add(1, $u8)), "\n";
echo C(new Mul($i8, 2.5)), "\n";               // a float scalar with an integer tensor: Float64
echo C(new Add($f32, 1)), "\n";                // an int scalar with a float tensor: the tensor's dtype
echo C(new Add($f32, 0.1)), "\n";              // rounded to Float32 first
echo C(new Add($f16, 0.1)), "\n";
echo C(new Add($b, 1)), "\n";                  // an int scalar with a bool tensor: Int64
echo C(new Add($b, 1.5)), "\n";                // a float scalar with a bool tensor: Float64
echo C(new BitwiseAnd($b, true)), "\n";
echo C(new Equal($i8, 2)), "\n";
echo C(new Less($f32, 2.5)), "\n";
echo C(new Div($i8, 2)), "\n";                 // true division: Float64
echo C(new Div($u8, -2)), "\n";                // the scalar becomes Float64 as well: no wrap
echo C(new Div($f32, 2)), "\n";
echo C(new Pow($i8, 2)), "\n";
echo C(new Pow(2, T(DType::Int8, [3], [1, 2, 3]))), "\n";
echo C(new Maximum($f32, 2)), "\n";
echo C(new Remainder($i8, 3)), "\n";
echo C(new FloorDivide(T(DType::Int8, [3], [7, -7, 0]), 2)), "\n";
echo C(new Where($b, 1, 2)), "\n";             // two scalars: Int64
echo C(new Where($b, 1, 2.5)), "\n";           // Float64
echo C(new Where($b, $f16, 3)), "\n";
echo C(new Where($b, true, false)), "\n";
// the dtype of the expression is known when it is built
$e = new Add($i8, 1.5);
echo $e->dtype->name, ' ', $e->operands[1]->dtype->name, ' ', $e->operands[1]->op->name, "\n";
// two scalars alone
echo C(new Add(1, 2)), ' ', C(new Add(1, 2.5)), ' ', C(new Neg(2)), ' ', C(new BitwiseOr(true, false)), "\n";
echo E(fn() => new Add(true, true)), "\n";
echo E(fn() => new Where($b, 300, T(DType::UInt8, [2]))), "\n", E(fn() => new Maximum($i8, -129)), "\n", E(fn() => (new Add(T(DType::Int64, [1]), PHP_INT_MAX))->dtype->name), " ", E(fn() => new Add(T(DType::UInt64, [1]), -1)), "\n";
echo C(new Add(T(DType::Float32, [1], [1]), 300)), C(new Add(T(DType::Int16, [1], [1]), 300)), "\n";
// unknown dtype: the scalar is checked when the dtype is known
$w = new Input('w');
$e = new Add($w, 200);
echo E(fn() => $e->compute(['w' => T(DType::Int8, [1], [1])])), ' ', C($e, ['w' => T(DType::Int16, [1], [1])]), ' ', E(fn() => $e->withInputs(['w' => T(DType::Int8, [1], [1])])), "\n";
// values inside tensors still wrap
echo C(new Add(T(DType::Int8, [1], [100]), T(DType::Int8, [1], [100]))), "\n";
// update_slice, pad, full and where take the dtype of the tensor
$f = T(DType::Float32, [2, 2]);
echo C(new UpdateSlice($f, 9, [0, 1])), C(new UpdateSlice(T(DType::Int8, [3], [1, 2, 3]), 7, [2])), C(new UpdateSlice(T(DType::Bool, [2]), true, [1])), "\n";
echo E(fn() => (new UpdateSlice($f, 9, [0, 2]))->compute()), "\n", E(fn() => new UpdateSlice(T(DType::Int8, [2]), 1.5, [0])), "\n", E(fn() => new UpdateSlice(T(DType::Int8, [2]), 200, [0])), "\n", E(fn() => new UpdateSlice(T(DType::Bool, [2]), 1, [0])), "\n";
echo C(new UpdateSlice($f, 2.5, [new Sum(T(DType::Int32, [2], [1, 0]), 0, false), 0])) , "\n";
echo C(new Pad(T(DType::Int8, [1], [1]), [[1, 0]], 5)), E(fn() => new Pad(T(DType::Int8, [1], [1]), [[1, 0]], 200)), E(fn() => new Full([1], 200, DType::Int8)), C(new Full([1], 2, DType::Float16)), "\n";
--EXPECT--
Int8[2,3,-128]
ValueError: 200 is out of range for Int8; cast() the tensor first
ValueError: -1 is out of range for UInt8; cast() the tensor first
ValueError: 256 is out of range for UInt8; cast() the tensor first UInt8[0,1,254]Int8[-127,-126,-1]Int8[-128,-127,-2]
UInt8[2,3,0]
Float64[2.5,5.0,317.5]
Float32[2.0,3.0,4.0]
Float32[1.100000023841858,2.0999999046325684,3.0999999046325684]
Float16[1.099609375,2.099609375]
Int64[2,1]
Float64[2.5,1.5]
Bool[true,false]
Bool[false,true,false]
Bool[true,true,false]
Float64[0.5,1.0,63.5]
Float64[-0.5,-1.0,-127.5]
Float32[0.5,1.0,1.5]
Int8[1,4,1]
Int8[2,4,8]
Float32[2.0,2.0,3.0]
Int8[1,2,1]
Int8[3,-4,0]
Int64[1,2]
Float64[1.0,2.5]
Float16[1.0,3.0]
Bool[true,false]
Float64 Float64 Constant
Int643 Float643.5 Int64-2 Booltrue
TypeError: add() is not defined for bool operands; use bitwise_and()/bitwise_or() for logic, or cast() them to a number first (cast($x, DType::Int64))
ValueError: 300 is out of range for UInt8; cast() the tensor first
ValueError: -129 is out of range for Int8; cast() the tensor first
"Int64" ValueError: -1 is out of range for UInt64; cast() the tensor first
Float32[301.0]Int16[301]
ValueError: 200 is out of range for Int8; cast() the tensor first Int16[201] ValueError: 200 is out of range for Int8; cast() the tensor first
Int8[-56]
Float32[[0.0,9.0],[0.0,0.0]]Int8[1,2,7]Bool[false,true]
ValueError: update_slice(): the region does not fit axis 1 (length 2)
TypeError: Skein\UpdateSlice::__construct(): Argument #2 ($values) the float value does not fit a Int8 tensor; use a Skein\Cast
ValueError: Skein\UpdateSlice::__construct(): Argument #2 ($values) 200 is out of range for Int8; cast the tensor first (Skein\Cast)
TypeError: Skein\UpdateSlice::__construct(): Argument #2 ($values) a bool tensor can only hold bool values
Float32[[0.0,0.0],[2.5,0.0]]
Int8[5,1]ValueError: Skein\Pad::__construct(): Argument #3 ($value) 200 is out of range for Int8; cast the tensor first (Skein\Cast)ValueError: Skein\Full::__construct(): Argument #2 ($value) 200 is out of range for Int8; cast the tensor first (Skein\Cast)Float16[2.0]
