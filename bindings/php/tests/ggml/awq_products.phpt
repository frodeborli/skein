--TEST--
ggml-cuda, with the plugin's own AWQ product off (option awq_kernel=off; round 91: tests/ggml/awq_kernel.phpt has the own one): under numerics 'mixed' a 4-bit AWQ product (matmul_nbits with zero points, Float16 scales) of a Q8_1 activation is ggml's integer product of the weight as libskein's loader converts it (Q4_1: d = s, m = -z s rounded to Float16): bit for bit the product with Skein\load()'s tensor of the same compressed-tensors checkpoint, for 1, 4 and 20 rows (MMVQ of the activation's source; MMQ).
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, MatMulNbits, Permute};

$N = 64; $K = 256; $nb = $K / 32;
mt_srand(7);
$qb = ''; for ($i = 0; $i < $N * $K / 2; $i++) $qb .= chr(mt_rand(0, 255));   // feature 2j in the low nibble of byte j: also the Int32 packing (feature j in nibble j)
$z = []; for ($r = 0; $r < $N; $r++) for ($b = 0; $b < $nb; $b++) $z[$r][$b] = mt_rand(0, 15);
$zu4 = ''; for ($i = 0; $i < $N * $nb; $i += 2) $zu4 .= chr($z[intdiv($i, $nb)][$i % $nb] | $z[intdiv($i + 1, $nb)][($i + 1) % $nb] << 4);
$zi32 = []; for ($g = 0; $g < $N / 8; $g++) for ($b = 0; $b < $nb; $b++) { $v = 0; for ($i = 0; $i < 8; $i++) $v |= $z[$g * 8 + $i][$b] << (4 * $i); $zi32[] = $v > 0x7fffffff ? $v - 0x100000000 : $v; }
$sf = []; for ($i = 0; $i < $N * $nb; $i++) $sf[] = mt_rand(1, 300) / 7919.0;
$s = Buffer::fromString(pack('g*', ...$sf))->view(DType::Float32, [$N, $nb])->convert(DType::Float16);
$dir = sys_get_temp_dir() . '/skein-awq-' . getmypid();
@mkdir($dir);
Skein\save(['l.weight_packed' => Buffer::fromString($qb)->view(DType::Int32, [$N, $K / 8]), 'l.weight_scale' => $s,
    'l.weight_zero_point' => Buffer::fromString(pack('l*', ...$zi32))->view(DType::Int32, [$N / 8, $nb]), 'l.weight_shape' => Buffer::fromString(pack('q*', $N, $K))->view(DType::Int64, [2])], "$dir/m.safetensors");
$W = Skein\load("$dir/m.safetensors")->outputs['l.weight'];
$x = new Input('x', DType::Float16, ['t', $K]);
$xq = new Cast(new Cast(new Cast($x, DType::Float32), 'q8_1'), DType::Float16);
$Bq = Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]);
$Z = Buffer::fromString($zu4)->view(DType::UInt4, [$N, $nb]);
$mixed = new Graph(['nbits' => new MatMulNbits($xq, $Bq, $s, $Z, $N, $K, 32), 'loaded' => new MatMul($xq, new Permute(new Cast($W, DType::Float16), [1, 0]))]);
$pm = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_kernel' => 'off'], numerics: 'mixed');
foreach ([1, 4, 20] as $T) {
    $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = mt_rand(-1000, 1000) / 250.0;
    $xt = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16);
    $host = fn($t) => $t->to(Buffers\CpuDevice::get());
    [$a, $b] = array_map($host, $pm->compute($mixed, ['x' => $xt]));
    printf("T=%d: %s\n", $T, $a->buffer->toString() === $b->buffer->toString() ? 'the loaded weight\'s product, bit for bit' : 'differs');
}
array_map('unlink', glob("$dir/*")); rmdir($dir);
?>
--EXPECT--
T=1: the loaded weight's product, bit for bit
T=4: the loaded weight's product, bit for bit
T=20: the loaded weight's product, bit for bit
