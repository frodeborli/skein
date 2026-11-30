--TEST--
dequantize_blocks(): blocks of every GGUF format back to Float32 on the host equal cast(quantized(...), Float32) on the reference backend (what Weights::rows() of a quantised embedding table returns); a wrong byte count is refused
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Quantized};
mt_srand(7);
foreach (['q4_0' => 18, 'q4_1' => 20, 'q5_0' => 22, 'q8_0' => 34, 'q4_k' => 144, 'q5_k' => 176, 'q6_k' => 210] as $f => $bb) {
    $per = str_ends_with($f, '_k') ? 256 : 32;
    $n = 2 * 512;
    $bytes = '';
    for ($k = 0; $k < $n / $per * $bb; $k++) $bytes .= chr(mt_rand(0, 255));
    $t = Buffer::fromString($bytes)->view(DType::UInt8, [strlen($bytes)]);
    $want = (new Skein\Project(backend: 'reference'))->compute(new Cast(new Quantized($t, $f, [2, 512]), DType::Float32))->toArray();   /* (the reference's: a GPU's of these random scales, NaN and infinities among them, may differ) */
    $got = Skein\dequantize_blocks($t, $f, [2, 512]);
    $str = fn(array $r) => json_encode(array_map(fn($row) => array_map(fn($x) => is_nan($x) ? 'nan' : (is_infinite($x) ? ($x > 0 ? 'inf' : '-inf') : $x), $row), $r));   /* (random scales: some infinite or NaN) */
    echo "$f: ", json_encode($got->shape->toArray()), ' ', $str($got->toArray()) === $str($want) ? 'equal' : 'DIFFERENT', "\n";
}
try { Skein\dequantize_blocks(Buffer::fromString(str_repeat("\0", 33))->view(DType::UInt8, [33]), 'q8_0', [32]); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
?>
--EXPECT--
q4_0: [2,512] equal
q4_1: [2,512] equal
q5_0: [2,512] equal
q8_0: [2,512] equal
q4_k: [2,512] equal
q5_k: [2,512] equal
q6_k: [2,512] equal
Skein\dequantize_blocks(): Argument #1 ($blocks) must hold the 34 bytes of 32 elements of q8_0
