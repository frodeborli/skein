--TEST--
philox(): Philox4x32-10 bits (Random123's known answer for counter 0 and key 0; a counter and key with their high words set, as Random123's reference computes them), any shape, the counter offset in blocks of 4 words
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Philox;
$hex = fn($e) => implode(' ', array_map(fn($v) => sprintf('%08x', $v), $e->compute()->toArray()));
echo $hex(new Philox(0, 0, [4])), "\n";
echo $hex(new Philox(-1, 0xffffffff, [4])), "\n";
echo $hex(new Philox(0, 0, [6])), "\n";
echo $hex(new Philox(0, 1, [2])), "\n";   /* (block 1: the words 4 .. 5 of offset 0) */
$s = Buffer::fromString(pack('q', 7))->view(DType::Int64, []);
$o = (new Philox($s, 3, [2, 2]))->compute()->toArray();
$f = (new Philox(7, 3, [4]))->compute()->toArray();
echo json_encode($o === array_chunk($f, 2) ? 'tensor seed as int seed' : 'different'), "\n";
?>
--EXPECT--
6627e8d5 e169c58d bc57ac4c 9b00dbd8
c25672de 7c03af71 c1b7863e 1d02bb96
6627e8d5 e169c58d bc57ac4c 9b00dbd8 f8e4cca4 5cb200db
f8e4cca4 5cb200db
"tensor seed as int seed"
