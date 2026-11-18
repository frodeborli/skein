--TEST--
pjrt: the arithmetic and input rules (docs/design/semantics.md, ../backend_rules.inc): float -> int casts as PHP's (int) (XLA saturates: lowered as truncation, NaN and infinities 0, a wrap modulo 2^64), int -> Float32 rounded once, % and Remainder, integer errors after compute, stride-0, read-only and transposed tensors as Inputs and as operands
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../backend_rules.inc';
run_rules(new Skein\Project(backend: 'pjrt'));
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
