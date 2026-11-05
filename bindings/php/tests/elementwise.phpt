--TEST--
Elementwise primitives: values, integer wrap-around, divisions, shifts, NaN, complex, rounding after every operation
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph};
use function Skein\{neg, exp, log, sqrt, sin, reciprocal, add, sub, mul, div, pow, maximum, less, equal, floor_divide, remainder, bitwise_and, bitwise_or, bitwise_xor, bitwise_left_shift, bitwise_right_shift, where, cast};

$f = T(DType::Float64, [4], [-2.0, 0.0, 1.0, 4.0]);
$g = T(DType::Float64, [4], [3.0, -2.0, 0.5, 2.0]);
echo C(neg($f)), "\n", C(exp(T(DType::Float64, [2], [0.0, 1.0]))), "\n", C(log(T(DType::Float64, [3], [1.0, M_E, 0.0]))), "\n";
echo C(sqrt(T(DType::Float64, [3], [4.0, 2.0, -1.0]))), "\n", C(sin(T(DType::Float64, [2], [0.0, M_PI_2]))), "\n", C(reciprocal($f)), "\n";
echo C(add($f, $g)), "\n", C(sub($f, $g)), "\n", C(mul($f, $g)), "\n", C(div($f, $g)), "\n", C(pow($f, $g)), "\n", C(maximum($f, $g)), "\n";
echo C(less($f, $g)), "\n", C(equal($f, $f)), "\n";
// floor_divide and remainder: the sign of the divisor, zero divisors
$a = T(DType::Int32, [6], [7, -7, 7, -7, 5, 0]);
$b = T(DType::Int32, [6], [2, 2, -2, -2, 0, 3]);
echo C(floor_divide($a, $b)), "\n", C(remainder($a, $b)), "\n";
$fa = T(DType::Float64, [6], [7.5, -7.5, 7.5, -7.5, 5.0, 0.0]);
$fb = T(DType::Float64, [6], [2.0, 2.0, -2.0, -2.0, 0.0, 3.0]);
echo C(floor_divide($fa, $fb)), "\n", C(remainder($fa, $fb)), "\n";
// INT_MIN // -1 wraps
echo C(floor_divide(T(DType::Int8, [1], [-128]), T(DType::Int8, [1], [-1]))), "\n";
// unsigned
echo C(floor_divide(T(DType::UInt8, [2], [255, 7]), T(DType::UInt8, [2], [2, 0]))), "\n";
// integers wrap
echo C(add(T(DType::Int8, [2], [127, -128]), T(DType::Int8, [2], [1, -1]))), "\n";
echo C(mul(T(DType::UInt8, [2], [200, 3]), T(DType::UInt8, [2], [2, 100]))), "\n";
echo C(add(T(DType::Int64, [1], [PHP_INT_MAX]), T(DType::Int64, [1], [1]))), "\n";
echo C(pow(T(DType::Int8, [3], [2, 3, -2]), T(DType::Int8, [3], [3, 5, 3]))), "\n";
echo E(fn() => pow(T(DType::Int32, [1], [2]), T(DType::Int32, [1], [-1]))->compute()), "\n";
echo C(pow(T(DType::UInt8, [1], [2]), T(DType::UInt8, [1], [9]))), "\n";
// bitwise and shifts
$x = T(DType::Int8, [5], [-1, 1, 64, -128, 5]);
$s = T(DType::Int8, [5], [1, 7, 1, 7, 8]);
echo C(bitwise_left_shift($x, $s)), "\n", C(bitwise_right_shift($x, $s)), "\n";
echo C(bitwise_right_shift(T(DType::Int8, [3], [-128, 64, -1]), T(DType::Int8, [3], [-1, 100, 9]))), "\n";
echo C(bitwise_left_shift(T(DType::UInt8, [3], [255, 1, 1]), T(DType::UInt8, [3], [1, 7, 8]))), "\n";
echo C(bitwise_and(T(DType::UInt8, [2], [12, 10]), T(DType::UInt8, [2], [10, 6]))), C(bitwise_or(T(DType::UInt8, [2], [12, 10]), 1)), C(bitwise_xor(T(DType::Int8, [2], [12, -1]), T(DType::Int8, [2], [10, 5]))), "\n";
echo C(bitwise_xor(T(DType::Bool, [4], [true, true, false, false]), T(DType::Bool, [4], [true, false, true, false]))), "\n";
// NaN and infinity
$n = T(DType::Float64, [3], [NAN, 1.0, INF]);
echo C(maximum($n, T(DType::Float64, [3], [1.0, NAN, 5.0]))), "\n", C(less($n, 2)), "\n", C(equal($n, $n)), "\n";
// where
echo C(where(T(DType::Bool, [3], [true, false, true]), T(DType::Int8, [3], [1, 2, 3]), T(DType::Int16, [3], [10, 20, 30]))), "\n";
// complex
$c = T(DType::Complex128, [2], [[1.0, 2.0], [0.0, -1.0]]);
$d = T(DType::Complex128, [2], [[3.0, -1.0], [2.0, 2.0]]);
echo C(add($c, $d)), C(mul($c, $d)), C(div($c, $d)), "\n", C(neg($c)), C(exp(T(DType::Complex128, [1], [[0.0, 0.0]]))), C(sqrt(T(DType::Complex128, [2], [[-4.0, 0.0], [3.0, 4.0]]))), "\n";
echo C(equal($c, $c)), C(pow($c, 2)), C(reciprocal($c)), "\n";
// float16 and float32 round after every operation
echo C(add(T(DType::Float16, [1], [1.0]), T(DType::Float16, [1], [0.0004]))), C(mul(T(DType::Float32, [1], [16777216.0]), T(DType::Float32, [1], [1.0000001]))), "\n";
echo C(exp(T(DType::BFloat16, [1], [1.0]))), C(sqrt(T(DType::Float8E4M3, [1], [2.0]))), "\n";
--EXPECT--
Float64[2.0,-0.0,-1.0,-4.0]
Float64[1.0,2.718281828459045]
Float64[0.0,1.0,"-Inf"]
Float64[2.0,1.4142135623730951,"NaN"]
Float64[0.0,1.0]
Float64[-0.5,"Inf",1.0,0.25]
Float64[1.0,-2.0,1.5,6.0]
Float64[-5.0,2.0,0.5,2.0]
Float64[-6.0,-0.0,0.5,8.0]
Float64[-0.6666666666666666,-0.0,2.0,2.0]
Float64[-8.0,"Inf",1.0,16.0]
Float64[3.0,0.0,1.0,4.0]
Bool[true,false,false,false]
Bool[true,true,true,true]
Int32[3,-4,-4,3,0,0]
Int32[1,1,-1,-1,0,0]
Float64[3.0,-4.0,-4.0,3.0,"Inf",0.0]
Float64[1.5,0.5,-0.5,-1.5,"NaN",0.0]
Int8[-128]
UInt8[127,0]
Int8[-128,127]
UInt8[144,44]
Int64[-9223372036854775808]
Int8[8,-13,-8]
ValueError: Integers to negative integer powers are not allowed
UInt8[0]
Int8[-2,-128,-128,0,0]
Int8[-1,0,32,-1,0]
Int8[-1,0,-1]
UInt8[254,128,0]
UInt8[8,2]UInt8[13,11]Int8[6,-6]
Bool[false,true,true,false]
Float64["NaN","NaN","Inf"]
Bool[false,true,false]
Bool[false,true,true]
Int16[1,20,3]
Complex128[[4.0,1.0],[2.0,1.0]]Complex128[[5.0,5.0],[2.0,-2.0]]Complex128[[0.1,0.7000000000000001],[-0.25,-0.25]]
Complex128[[-1.0,-2.0],[-0.0,1.0]]Complex128[[1.0,0.0]]Complex128[[0.0,2.0],[2.0,1.0]]
Bool[true,true]Complex128[[-3.0,4.0],[-1.0,-0.0]]Complex128[[0.2,-0.4],[-0.0,1.0]]
Float16[1.0]Float32[16777218.0]
BFloat16[2.71875]Float8E4M3[1.375]
