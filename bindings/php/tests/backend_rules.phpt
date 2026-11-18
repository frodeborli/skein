--TEST--
the reference backend follows the arithmetic and input rules (docs/design/semantics.md): float -> int casts as PHP's (int), int -> Float32 rounded once, % (truncated) and Remainder (floor), integer errors after compute with ext-buffers' wording, stride-0, read-only and transposed tensors as Inputs and as operands
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/backend_rules.inc';
run_rules(new Skein\Project(backend: 'reference'));
?>
--EXPECT--
cast Float64 to Int32: ok
cast Float64 to Int16: ok
cast Float64 to UInt16: ok
cast Float64 to Int8: ok
cast Float64 to UInt8: ok
cast Float64 to Int64: ok
cast Float32 to Int32: ok
cast Float32 to Int16: ok
cast Float32 to UInt16: ok
cast Float32 to Int8: ok
cast Float32 to UInt8: ok
cast Float32 to Int64: ok
cast to Float32 rounds once: ok
cast Int64 to BFloat16 rounds once: ok
cast Float64 to BFloat16 rounds once: ok
max and min of rows of infinities: ok
a BFloat16 and a Float16 constant round once: ok
float %: ok
float Remainder: ok
int %: ok
int Remainder: ok
int % 0: DivisionByZeroError: Modulo by zero
int ** -1: ValueError: Negative exponent in an integer power; convert() to a float dtype first
int << -1: ArithmeticError: Bit shift by negative number
input stride 0: ok
operand stride 0: ok
input read-only: ok
operand read-only: ok
input transposed: ok
operand transposed: ok
