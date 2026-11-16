--TEST--
Type promotion table: every pair of dtypes, bool and complex rules
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Skein\{Mul, Add, BitwiseOr, Less, Equal, Div, FloorDivide, Maximum, Where, BitwiseLeftShift, BitwiseAnd};

// the type promotion table: add() of two 1-element tensors; "-" is a TypeError
$names = ['Bool', 'Int8', 'Int16', 'Int32', 'Int64', 'UInt8', 'UInt16', 'UInt32', 'UInt64', 'Float16', 'BFloat16', 'Float32', 'Float64', 'Complex64', 'Complex128', 'Float8E4M3', 'Float8E5M2', 'Complex32', 'BComplex32'];
$short = fn($n) => str_replace(['Float8E4M3', 'Float8E5M2', 'Complex', 'Float', 'BFloat16', 'UInt', 'Int'], ['F8a', 'F8b', 'C', 'F', 'BF16', 'U', 'I'], $n);
$t = [];
foreach ($names as $n) $t[$n] = T(constant("Buffers\\DType::$n"), [1]);
foreach ($names as $a) {
    $row = [];
    foreach ($names as $b) {
        try { $row[] = $short((new Mul($t[$a], $t[$b]))->dtype->name); } catch (TypeError $e) { $row[] = '-'; }
    }
    printf("%-5s %s\n", $short($a), implode(' ', array_map(fn($c) => sprintf('%-5s', $c), $row)));
}
// bool arithmetic, and the operations that are defined for bool
echo E(fn() => new Add($t['Bool'], $t['Bool'])), "\n";
echo E(fn() => (new BitwiseOr($t['Bool'], $t['Bool']))->dtype->name), "\n";
echo E(fn() => (new Less($t['Bool'], $t['Bool']))->dtype->name), "\n";
echo E(fn() => (new Less($t['Complex64'], $t['Complex64']))->dtype->name), "\n";
echo E(fn() => (new Equal($t['Complex64'], $t['Int8']))->dtype->name), "\n";
echo E(fn() => (new Div($t['Int8'], $t['Int8']))->dtype->name), "\n";
echo E(fn() => (new Div($t['Float16'], $t['Float16']))->dtype->name), "\n";
echo E(fn() => (new Div($t['Bool'], $t['Bool']))->dtype->name), "\n";
echo E(fn() => (new FloorDivide($t['Complex64'], $t['Complex64']))->dtype->name), "\n";
echo E(fn() => (new Maximum($t['Bool'], $t['Bool']))->dtype->name), "\n";
echo E(fn() => (new Where($t['Bool'], $t['Int8'], $t['UInt8']))->dtype->name), "\n";
echo E(fn() => (new Where($t['Int8'], $t['Int8'], $t['UInt8']))->dtype->name), "\n";
echo E(fn() => (new BitwiseLeftShift($t['Bool'], $t['Bool']))->dtype->name), "\n";
echo E(fn() => (new BitwiseAnd($t['Float32'], $t['Int8']))->dtype->name), "\n";
--EXPECT--
Bool  -     I8    I16   I32   I64   U8    U16   U32   U64   F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
I8    I8    I8    I16   I32   I64   I16   I32   I64   -     F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
I16   I16   I16   I16   I32   I64   I16   I32   I64   -     F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
I32   I32   I32   I32   I32   I64   I32   I32   I64   -     F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
I64   I64   I64   I64   I64   I64   I64   I64   I64   -     F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
U8    U8    I16   I16   I32   I64   U8    U16   U32   U64   F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
U16   U16   I32   I32   I32   I64   U16   U16   U32   U64   F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
U32   U32   I64   I64   I64   I64   U32   U32   U32   U64   F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
U64   U64   -     -     -     -     U64   U64   U64   U64   F16   BF16  F32   F64   C64   C128  F8a   F8b   C32   BC32 
F16   F16   F16   F16   F16   F16   F16   F16   F16   F16   F16   -     F32   F64   C64   C128  -     -     C32   -    
BF16  BF16  BF16  BF16  BF16  BF16  BF16  BF16  BF16  BF16  -     BF16  F32   F64   C64   C128  -     -     -     BC32 
F32   F32   F32   F32   F32   F32   F32   F32   F32   F32   F32   F32   F32   F64   C64   C128  F32   F32   C64   C64  
F64   F64   F64   F64   F64   F64   F64   F64   F64   F64   F64   F64   F64   F64   C128  C128  F64   F64   C128  C128 
C64   C64   C64   C64   C64   C64   C64   C64   C64   C64   C64   C64   C64   C128  C64   C128  C64   C64   C64   C64  
C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128  C128 
F8a   F8a   F8a   F8a   F8a   F8a   F8a   F8a   F8a   F8a   -     -     F32   F64   C64   C128  F8a   -     -     -    
F8b   F8b   F8b   F8b   F8b   F8b   F8b   F8b   F8b   F8b   -     -     F32   F64   C64   C128  -     F8b   -     -    
C32   C32   C32   C32   C32   C32   C32   C32   C32   C32   C32   -     C64   C128  C64   C128  -     -     C32   -    
BC32  BC32  BC32  BC32  BC32  BC32  BC32  BC32  BC32  BC32  -     BC32  C64   C128  C64   C128  -     -     -     BC32 
TypeError: add() is not defined for bool operands; use bitwise_and()/bitwise_or() for logic, or cast() them to a number first (cast($x, DType::Int64))
"Bool"
"Bool"
TypeError: less() is not defined for Complex64 operands: they have no order
"Bool"
"Float64"
"Float16"
"Float64"
TypeError: floor_divide() is not defined for complex operands; use div() and the real or imaginary parts instead
TypeError: maximum() is not defined for Bool operands: they have no order; cast() them to Int8 first
"Int16"
TypeError: where(): the condition must be bool, got Int8; compare it first, e.g. less(0, $c), or cast($c, DType::Bool)
TypeError: bitwise_left_shift() needs integer operands, got Bool; cast() them to an integer type (cast($x, DType::Int64))
TypeError: bitwise_and() needs integer or bool operands, got Float32; cast() them to an integer type (cast($x, DType::Int64))
