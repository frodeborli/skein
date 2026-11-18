--TEST--
ggml: round 59's defects on every ggml device: (1) a Float32 product of a convolution's size (64 x 2880 by 2880 x 320) at matmul precision 'highest' is Float32 (within 2^-21 of sum |a b|): ggml-cuda's products were classed 'highest' by a probe whose sum of 255 ones hid TF32's rounding and whose 4-row product took an exact kernel, so its 'highest' products were TF32 (Stable Diffusion's images 0.06 from the CPU's); (2) a strided view of another device's result used as a constant ("ggml: a weight in memory it cannot read"; now packed through the host)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\{Add, MatMul, Mul, Permute};

function host(Tensor $t): array { return unpack('g*', ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString()); }
mt_srand(59);
$M = 64; $K = 2880; $N = 320;
$av = []; for ($i = 0; $i < $M * $K; $i++) $av[] = mt_rand(-1000000, 1000000) / 999983;
$wv = []; for ($i = 0; $i < $N * $K; $i++) $wv[] = mt_rand(-1000000, 1000000) / 1000003;
$a = Buffer::fromString(pack('g*', ...$av))->view(DType::Float32, [$M, $K]);
$w = Buffer::fromString(pack('g*', ...$wv))->view(DType::Float32, [$N, $K]);
$af = unpack('g*', $a->buffer->toString()); $wf = unpack('g*', $w->buffer->toString());   /* (the Float32 values) */
$want = $abs = [];
for ($m = 0; $m < $M; $m += 7) for ($n = 0; $n < $N; $n += 11) {   /* (a sample of the results, in Float64) */
    $s = 0.0; $sa = 0.0;
    for ($k = 0; $k < $K; $k++) { $p = $af[1 + $m * $K + $k] * $wf[1 + $n * $K + $k]; $s += $p; $sa += abs($p); }
    $want[$m * $N + $n] = $s; $abs[$m * $N + $n] = $sa;
}
$e = new MatMul(new Input('a', DType::Float32, [$M, $K]), new Permute($w, [1, 0]));
$bad = '';
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $g = new Graph(['y' => $e]);
    $y = host((new Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy'))->compute($g, ['a' => $a], 'y')[0]);
    $worst = 0.0;
    foreach ($want as $i => $v) $worst = max($worst, abs($y[$i + 1] - $v) / $abs[$i]);
    if ($worst > 2 ** -21) $bad .= sprintf("%s: an error of %.3g of sum |a b| (Float32: 2^-21 = %.3g)\n", $d, $worst, 2 ** -21);
}
echo $bad === '' ? "every ggml device: Float32 at 'highest'\n" : $bad;

// (2) a strided view of a result of one device (a permute of ggml-cpu's) used as a constant on each device
$x = Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
[$t] = (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute((new Graph(['t' => new Permute(new Add(new Input('x', DType::Float32, [2, 3]), 0.0), [1, 0])])), ['x' => $x], 't');
$out = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    try { [$z] = (new Project(backend: 'ggml', options: ['device' => $d]))->compute((new Graph(['z' => new Mul($t, 2.0)])), [], 'z'); $out[json_encode(host($z))][] = $d; }
    catch (Throwable $ex) { $out[$ex->getMessage()][] = $d; }
}
foreach ($out as $r => $ds) echo count($ds) === count(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-rpc'))) ? 'every ggml device' : implode(', ', $ds), ": $r\n";
?>
--EXPECT--
every ggml device: Float32 at 'highest'
every ggml device: {"1":2,"2":8,"3":4,"4":10,"5":6,"6":12}
