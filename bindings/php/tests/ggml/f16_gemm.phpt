--TEST--
ggml-cuda, option f16_gemm_rows (round 87): a product of a Float16 weight with that many rows or more is one cuBLAS product of the activation rounded to Float16, summed in Float32 (gemm_f16.cu): within Float32 summation of the product of the rounded activation, and the rounded activation is what it multiplies; fewer rows keep the default path, bit for bit
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute, Cast};

$K = 256; $N = 192; $R = 40;
mt_srand(7);
$w = []; for ($i = 0; $i < $N * $K; $i++) $w[] = (mt_rand() / mt_getrandmax() - 0.5) / 8;
$x = []; for ($i = 0; $i < $R * $K; $i++) $x[] = mt_rand() / mt_getrandmax() - 0.5;
$ref = new Project(backend: 'reference');
$W16 = $ref->compute(new Graph(['w' => new Cast(new Input('w', DType::Float32, [$N, $K]), DType::Float16)]), ['w' => Buffer::fromString(pack('g*', ...$w))->view(DType::Float32, [$N, $K])])[0];
$w16 = $ref->compute(new Graph(['w' => new Cast(new Input('w', DType::Float16, [$N, $K]), DType::Float32)]), ['w' => $W16])[0]->jsonSerialize();
$xr = fn(int $rows) => Buffer::fromString(pack('g*', ...array_slice($x, 0, $rows * $K)))->view(DType::Float32, [$rows, $K]);
$x16 = $ref->compute(new Graph(['x' => new Cast(new Cast(new Input('x', DType::Float32, [$R, $K]), DType::Float16), DType::Float32)]), ['x' => $xr($R)])[0]->jsonSerialize();
$prod = fn(int $rows) => new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$rows, $K]), new Permute(new Input('w', DType::Float16, [$N, $K]), [1, 0]))]);
$host = fn($t) => $t->to(Buffers\CpuDevice::get())->jsonSerialize();
$bad = [];
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $d) {
    $on = new Project(backend: 'ggml', options: ['device' => $d, 'f16_gemm_rows' => 17]);
    $off = new Project(backend: 'ggml', options: ['device' => $d]);
    $y = $host($on->compute($prod($R), ['x' => $xr($R), 'w' => $W16])[0]);
    [$e16, $e32] = [0.0, 0.0];
    for ($r = 0; $r < $R; $r++) for ($n = 0; $n < $N; $n++) {
        $a = 0.0; $b = 0.0;
        for ($k = 0; $k < $K; $k++) { $a += $x16[$r][$k] * $w16[$n][$k]; $b += $x[$r * $K + $k] * $w16[$n][$k]; }
        $e16 = max($e16, abs($y[$r][$n] - $a)); $e32 = max($e32, abs($y[$r][$n] - $b));
    }
    if ($e16 > 2e-6) $bad[] = "$d: $R rows off the product of the rounded activation by $e16";
    if ($e32 < 10 * $e16) $bad[] = "$d: $R rows not the product of the rounded activation ($e32 from the unrounded, $e16 from the rounded)";
    if ($host($on->compute($prod(16), ['x' => $xr(16), 'w' => $W16])[0]) !== $host($off->compute($prod(16), ['x' => $xr(16), 'w' => $W16])[0])) $bad[] = "$d: 16 rows differ from the default path";
}
echo $bad ? implode("\n", $bad) : 'ok', "\n";
?>
--EXPECT--
ok
