--TEST--
ggml: a product of a Float16 weight with 17 to 64 rows runs in parts of 16 rows on ggml-cuda (round 84: cuBLAS converted the whole weight to Float32 at every run; a batched decode step of 32 sequences spent 7 of its 27 ms converting): each part of 40 rows equals the product of its rows alone, bit for bit, and every device is within Float16 rounding of the exact product
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute};

$K = 256; $N = 192; $R = 40;
mt_srand(7);
$w = []; for ($i = 0; $i < $N * $K; $i++) $w[] = (mt_rand() / mt_getrandmax() - 0.5) / 8;
$x = []; for ($i = 0; $i < $R * $K; $i++) $x[] = mt_rand() / mt_getrandmax() - 0.5;
$W = Buffer::fromString(pack('g*', ...$w))->view(DType::Float32, [$N, $K])->to(Buffers\CpuDevice::get());
$W16 = (new Project(backend: 'reference'))->compute(new Graph(['w' => new Skein\Cast(new Input('w', DType::Float32, [$N, $K]), DType::Float16)]), ['w' => $W])[0];
$w16 = (new Project(backend: 'reference'))->compute(new Graph(['w' => new Skein\Cast(new Input('w', DType::Float16, [$N, $K]), DType::Float32)]), ['w' => $W16])[0]->jsonSerialize();
$prod = fn(int $rows) => new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$rows, $K]), new Permute(new Input('w', DType::Float16, [$N, $K]), [1, 0]))]);
$xs = fn(int $r0, int $rows) => Buffer::fromString(pack('g*', ...array_slice($x, $r0 * $K, $rows * $K)))->view(DType::Float32, [$rows, $K]);
$bad = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $all = $p->compute($prod($R), ['x' => $xs(0, $R), 'w' => $W16])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    $err = 0.0;
    for ($r = 0; $r < $R; $r++) for ($n = 0; $n < $N; $n++) {
        $e = 0.0; for ($k = 0; $k < $K; $k++) $e += $x[$r * $K + $k] * $w16[$n][$k];
        $err = max($err, abs($all[$r][$n] - $e));
    }
    if ($err > 2e-3) $bad[] = "$d: off by $err";
    if (!str_starts_with($d, 'ggml-cuda')) continue;
    foreach ([[0, 16], [16, 16], [32, 8]] as [$r0, $rows]) {   // (the parts: 16, 16 and 8 rows)
        $part = $p->compute($prod($rows), ['x' => $xs($r0, $rows), 'w' => $W16])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
        if ($part !== array_slice($all, $r0, $rows)) $bad[] = "$d: rows $r0.." . ($r0 + $rows - 1) . " differ from their product alone";
    }
}
echo $bad ? implode("\n", $bad) : 'ok', "\n";
?>
--EXPECT--
ok
