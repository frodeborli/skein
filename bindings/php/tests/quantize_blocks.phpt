--TEST--
quantize_blocks(): Q8_0 and Q4_K blocks as llama.cpp's reference quantisers write them (Q8_0: the int8 q of quantize_row_q8_0_ref, recomputed here in Float32 steps; Q4_K: an all-zero block is zero bytes, a dequantisation within the format's step), read back by quantized()
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Quantized};
$f32 = fn(float $v) => unpack('g', pack('g', $v))[1];
mt_srand(5);
$vals = array_map(fn() => $f32((mt_rand() / mt_getrandmax() - 0.5) * 3.0), range(1, 2 * 512));
for ($i = 512; $i < 768; $i++) $vals[$i] = 0.0;   /* (row 1, its first Q4_K block: zeros) */
$x = Buffer::fromString(pack('g*', ...$vals))->view(DType::Float32, [2, 512]);

$q8 = Skein\quantize_blocks($x, 'q8_0');
echo json_encode($q8->shape->toArray()), ' ', $q8->dtype->name, "\n";
$bytes = $q8->buffer->toString();
$bad = 0;
for ($b = 0; $b < 32; $b++) {
    $blk = array_slice($vals, 32 * $b, 32);
    $amax = max(array_map('abs', $blk));
    $d = $f32($amax / 127); $id = $d ? $f32(1 / $d) : 0.0;
    foreach ($blk as $j => $v) if (unpack('c', $bytes[34 * $b + 2 + $j])[1] !== (int)round($f32($v * $id))) $bad++;
}
echo "q8_0: $bad of 1024 q differ from quantize_row_q8_0_ref's\n";
$back = (new Cast(new Quantized($q8, 'q8_0', [2, 512]), DType::Float32))->compute()->toArray();
$worst = 0.0;
foreach ($vals as $i => $v) $worst = max($worst, abs($back[intdiv($i, 512)][$i % 512] - $v));
echo 'q8_0: back within half a step: ', $worst <= 1.5 / 127 / 2 * 1.01 ? 'yes' : "no ($worst)", "\n";

$q4 = Skein\quantize_blocks($x, 'q4_k');
echo json_encode($q4->shape->toArray()), "\n";
echo 'q4_k: the zero block is zero bytes: ', substr($q4->buffer->toString(), 2 * 144, 144) === str_repeat("\0", 144) ? 'yes' : 'no', "\n";
$back = (new Cast(new Quantized($q4, 'q4_k', [2, 512]), DType::Float32))->compute()->toArray();
$worst = 0.0;
foreach ($vals as $i => $v) $worst = max($worst, abs($back[intdiv($i, 512)][$i % 512] - $v));
echo 'q4_k: back within a step of 3 / 15: ', $worst <= 0.2 ? 'yes' : "no ($worst)", "\n";
try { Skein\quantize_blocks(Buffer::fromString(pack('g*', ...range(1, 40)))->view(DType::Float32, [40]), 'q8_0'); } catch (ValueError $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
try { Skein\quantize_blocks($x, 'q4_0'); } catch (ValueError $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECT--
[2,544] UInt8
q8_0: 0 of 1024 q differ from quantize_row_q8_0_ref's
q8_0: back within half a step: yes
[2,288]
q4_k: the zero block is zero bytes: yes
q4_k: back within a step of 3 / 15: yes
ValueError: Skein\quantize_blocks(): Argument #1 ($x) must have a last dimension of whole blocks of 32
ValueError: Skein\quantize_blocks(): Argument #2 ($format) must be "q8_0", "q5_0" or "q4_k"
