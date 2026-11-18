--TEST--
cast: integers, floats, bool, complex, low-precision and packed formats
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph};
use Skein\{Add, Cast, Flip, Permute, Reshape, Slice, Sum};

echo C(new Cast(T(DType::Float32, [4], [1.9, -1.9, 0.5, 300.7]), DType::Int32)), C(new Cast(T(DType::Float64, [3], [255.9, 256.0, -1.0]), DType::UInt8)), C(new Cast(T(DType::Int32, [3], [300, -1, 128]), DType::Int8)), C(new Cast(T(DType::Int8, [2], [-1, 5]), DType::UInt16)), "\n";
echo C(new Cast(T(DType::Int64, [2], [-1, PHP_INT_MAX]), DType::UInt64)), C(new Cast(T(DType::UInt64, [1], [-1]), DType::Float64)), C(new Cast(T(DType::Int32, [3], [1, 0, -3]), DType::Bool)), C(new Cast(T(DType::Float32, [4], [0.0, -0.0, NAN, 0.1]), DType::Bool)), "\n";
echo C(new Cast(T(DType::Bool, [2], [true, false]), DType::Float32)), C(new Cast(T(DType::Int32, [2], [16777217, -3]), DType::Float32)), C(new Cast(T(DType::Float64, [3], [0.1, 1e10, -2.5]), DType::Float32)), C(new Cast(T(DType::Float64, [3], [0.1, 65519.0, 70000.0]), DType::Float16)), C(new Cast(T(DType::Float32, [2], [1.0, 3.14159]), DType::BFloat16)), "\n";
echo C(new Cast(T(DType::Float64, [4], [0.5, 448.0, 1000.0, NAN]), DType::Float8E4M3FN)), C(new Cast(T(DType::Float64, [3], [1.0, 1e6, -57344.0]), DType::Float8E5M2)), C(new Cast(T(DType::Float8E4M3FN, [2], [448.0, 0.001953125]), DType::Float64)), "\n";
// Float64 to the 8-bit floats rounds once: values just above a tie whose nearest Float32 is the tie (rounding twice: down, to even)
echo C(new Cast(T(DType::Float64, [2], [1 + 2 ** -4 + 2 ** -30, -(1 + 2 ** -4 + 2 ** -30)]), DType::Float8E4M3FN)), C(new Cast(T(DType::Float64, [1], [1 + 2 ** -3 + 2 ** -30]), DType::Float8E5M2)), "\n";
echo C(new Cast(T(DType::Float32, [2], [1.5, 2.5]), DType::Complex64)), C(new Cast(T(DType::Complex128, [1], [[1.5, 2.5]]), DType::Float32)), C(new Cast(T(DType::Complex64, [2], [[0.0, 0.0], [0.0, 1.0]]), DType::Bool)), C(new Cast(T(DType::Complex128, [1], [[1.0, 2.0]]), DType::Complex32)), C(new Cast(T(DType::Int8, [1], [3]), DType::BComplex32)), "\n";
// packed formats
$i = T(DType::Int8, [2, 3], [-1, 7, -8, 1, 2, 3]);
$p = new Cast($i, DType::Int4);
echo $p->dtype->name, shape($p), ' ', C(new Cast($p, DType::Int8)), C(new Cast(new Cast(T(DType::Int8, [4], [1, 2, 3, 4]), DType::UInt2), DType::Int8)), C(new Cast(new Cast(T(DType::Int16, [3], [9, -1, 100]), DType::Int4), DType::Int16)), "\n";
echo C(new Cast(new Cast(T(DType::Float32, [4], [1.0, 6.0, 0.5, -3.0]), DType::Float4E2M1FN), DType::Float32)), C(new Cast(new Cast(T(DType::Float32, [5], [1.0, 0.25, 7.5, -1.0, 100.0]), DType::Float6E2M3FN), DType::Float32)), C(new Cast(new Cast(T(DType::Float32, [3, 3], [1, 2, 3, 4, 5, 6, 7, 0.5, 0.25]), DType::Float6E3M2FN), DType::Float32)), "\n";
// packed outputs have rows padded to whole bytes
$r = (new Cast(T(DType::Int8, [2, 3], [1, 2, 3, 4, 5, 6]), DType::Int4))->compute();
echo json_encode($r->strides), ' ', $r->buffer->byteLength, ' ', bin2hex($r->buffer->toString()), ' ', json_encode($r), "\n";
$r = (new Cast(T(DType::Int8, [2, 3], [1, 2, 3, 4, 5, 6]), DType::Float6E2M3FN))->compute();
echo json_encode($r->strides), ' ', $r->buffer->byteLength, "\n";
// packed inputs
$buf = Buffer::fromString("\x21\x43\x65\x87");
$pk = $buf->view(DType::UInt4, [2, 4]);
echo C($pk), C(new Add($pk, 1)), C(new Reshape($pk, [4, 2])), C(new Permute($pk, [1, 0])), C(new Sum($pk, 1)), C(new Slice($pk, [[1, 2], [1, 3]])), "\n";
echo C(new Flip(new Cast($pk, DType::Int4), 1)), "\n";
// dtype and shape of casts
$e = new Cast(T(DType::Int8, [2]), DType::Float64);
echo $e->dtype->name, ' ', json_encode($e->attributes), ' ', C(new Cast(3, DType::Float32)), C(new Cast(2.7, DType::Int8)), C(new Cast(true, DType::UInt8)), "\n";
--EXPECT--
Int32[1,-1,0,300]UInt8[255,0,255]Int8[44,-1,-128]UInt16[65535,5]
UInt64[-1,9223372036854775807]Float64[1.8446744073709552e+19]Bool[true,false,true]Bool[false,false,true,true]
Float32[1.0,0.0]Float32[16777216.0,-3.0]Float32[0.10000000149011612,10000000000.0,-2.5]Float16[0.0999755859375,65504.0,"Inf"]BFloat16[1.0,3.140625]
Float8E4M3FN[0.5,448.0,"NaN","NaN"]Float8E5M2[1.0,"Inf",-57344.0]Float64[448.0,0.001953125]
Float8E4M3FN[1.125,-1.125]Float8E5M2[1.25]
Complex64[[1.5,0.0],[2.5,0.0]]Float32[1.5]Bool[false,true]Complex32[[1.0,2.0]]BComplex32[[3.0,0.0]]
Int4[2,3] Int8[[-1,7,-8],[1,2,3]]Int8[1,2,3,0]Int16[-7,-1,4]
Float32[1.0,6.0,0.5,-3.0]Float32[1.0,0.25,7.5,-1.0,7.5]Float32[[1.0,2.0,3.0],[4.0,5.0,6.0],[7.0,0.5,0.25]]
[4,1] 4 21035406 [[1,2,3],[4,5,6]]
[4,1] 6
UInt4[[1,2,3,4],[5,6,7,8]]UInt4[[2,3,4,5],[6,7,8,9]]UInt4[[1,2],[3,4],[5,6],[7,8]]UInt4[[1,5],[2,6],[3,7],[4,8]]UInt64[10,26]UInt4[[6,7]]
Int4[[4,3,2,1],[-8,7,6,5]]
Float64 {"dtype":"float64"} Float323.0Int82UInt81
