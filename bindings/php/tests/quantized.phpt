--TEST--
quantized(): GGUF's block formats as tensors of libskein over their bytes; cast() dequantises them bit for bit as llama.cpp's to_float() does (the digests are of llama.cpp's output for these bytes), and the dequantised values compose; every other operation on them is an error (Q2_0, Q1_0, IQ4_NL: the digests of llama.cpp gguf-py's dequantize() of these bytes, ggml 1.0)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\Graph;
use Skein\{Add, Cast, Contiguous, MatMul, Permute, Quantized};

$fmts = ['q4_0' => [32, 18, [0]], 'q4_1' => [32, 20, [0, 2]], 'q5_0' => [32, 22, [0]], 'q8_0' => [32, 34, [0]], 'q4_k' => [256, 144, [0, 2]], 'q5_k' => [256, 176, [0, 2]], 'q6_k' => [256, 210, [208]],
    'q2_0' => [64, 18, [0]], 'q1_0' => [128, 18, [0]], 'iq4_nl' => [32, 18, [0]], 'iq4_xs' => [256, 136, [0]], 'iq3_s' => [256, 110, [0]]];
foreach ($fmts as $f => [$bs, $bb, $scales]) {
    mt_srand(11);
    $rows = 2; $nb = 3; $k = $nb * $bs;
    $bytes = '';
    for ($i = 0; $i < $rows * $nb * $bb; $i++) $bytes .= chr(mt_rand(0, 255));
    for ($b = 0; $b < $rows * $nb; $b++) foreach ($scales as $o) $bytes[$b * $bb + $o + 1] = chr(mt_rand(0, 255) & 0x7B);   // finite Float16 scales (their offsets in a block)
    $q = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $f, [$rows, $k]);
    $y = (new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => new Cast($q, DType::Float32)])), [])[0];
    echo $f, ' ', var_export($q->dtype, true), ' ', $q->op->value, ' ', sha1((new Contiguous($y))->compute()->buffer->toString()), "\n";
}
// a product with the dequantised weight, as a model writes it
$bytes = str_repeat("\x00\x38" . str_repeat("\x98", 16), 2);   // q4_0: d = 0.5 (Float16 0x3800), elements 0-15 the nibble 8: 0, elements 16-31 the nibble 9: 0.5
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [36]), 'q4_0', [2, 32]);
$x = Buffer::fromString(pack('g*', ...array_fill(0, 32, 1.0)))->view(DType::Float32, [1, 32]);
echo json_encode((new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => new MatMul($x, new Permute(new Cast($w, DType::Float32), [1, 0]))])), [])[0]->jsonSerialize()), "\n";
foreach ([fn() => new Add($w, 1), fn() => new Cast($w, DType::Int32), fn() => new Quantized(Buffer::fromString($bytes)->view(DType::UInt8, [36]), 'q4_0', [2, 30]), fn() => new Quantized(Buffer::fromString($bytes)->view(DType::UInt8, [36]), 'q9', [2, 32])] as $bad) {
    try { $bad(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
?>
--EXPECT--
q4_0 NULL tensor f7c3c1a178dd58bc66c701061a852db8771fef37
q4_1 NULL tensor 1ae44e668fb9fb6bc1b7327314990f960cf68a3c
q5_0 NULL tensor 6a5cd35e975fb03fd5b95a41d55cabfc61d04c06
q8_0 NULL tensor 12160f0641bc6a1558d2c55150bfd165286d38fe
q4_k NULL tensor c36b8548a448322a84f4cde0f631d4df87bbc232
q5_k NULL tensor c2b040bd05930d3872c5991e5469a7eac6be37e3
q6_k NULL tensor 40a164279411660a3c4c61364476832dcd69d797
q2_0 NULL tensor 60298e66af37c231a5c24e8239e4ef2c8d14253d
q1_0 NULL tensor 16cca05fdcb85f3fa2c0720838e1fc547257f7b2
iq4_nl NULL tensor 6677ee3bc9897df03b280ae1a25f27dae9b10ee5
iq4_xs NULL tensor d166f1d715063ebfdb34ee6cad49a8f5750c3189
iq3_s NULL tensor e97a2154ca22510becdb284c77881ca773fd7e01
[[8,8]]
TypeError: add() cannot read a Q4_0 tensor: cast() it to a floating point dtype (the dequantisation) first
TypeError: a Q4_0 tensor dequantises to a floating point dtype, not Int32
ValueError: Skein\Quantized::__construct(): Argument #3 ($shape) must end in a whole number of blocks of 32
ValueError: Skein\Quantized::__construct(): Argument #2 ($format) must be one of q4_0, q4_1, q5_0, q8_0, q4_k, q5_k, q6_k, mxfp4, nvfp4, q2_0, q1_0, iq4_nl, iq4_xs, iq3_s
