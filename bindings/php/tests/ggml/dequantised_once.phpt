--TEST--
ggml: a block-quantised weight that a plan dequantises when it is made (a product without llama.cpp's Q8_1 activation) is dequantised once: the plans of other shapes use the device's copy without making its bytes again (a 1B model took 10 s a plan)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 4096; $N = 4096;
mt_srand(5);
$nb = $N * $K / 32;
$blk = '';
for ($i = 0; $i < 34 * 64; $i++) $blk .= chr(mt_rand(0, 255));
for ($b = 0; $b < 64; $b++) $blk[$b * 34 + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 scales
$bytes = str_repeat($blk, $nb / 64);
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$N, $K]);
$g = new Graph(['y' => new MatMul(new Input('x', DType::Float16, ['batch', $K]), new Permute(new Cast($w, DType::Float16), [1, 0]))]);
$pg = new Project(backend: 'ggml', options: ['device' => Skein\backends()['ggml'][0]]);
$ms = [];
foreach ([1, 2, 3] as $T) {
    $pg->compute($g, ['x' => Buffer::fromString(str_repeat("\0\x3c", $T * $K), false)->view(DType::Float16, [$T, $K])]);
    $ms[] = end($pg->stats($g)['plans'])['compile_ms'];
}
echo count($pg->stats($g)['plans']), " plans\n";
echo $ms[1] < $ms[0] / 4 && $ms[2] < $ms[0] / 4 ? "the later plans did not dequantise again\n" : 'compile ms: ' . json_encode($ms) . "\n";
?>
--EXPECT--
3 plans
the later plans did not dequantise again
