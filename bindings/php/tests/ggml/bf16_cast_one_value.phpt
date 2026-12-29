--TEST--
ggml-cuda (compiler 4): a Float32 value cast to BFloat16 is the rounded value for every reader, as in PyTorch: the readers that compute in
Float32 read what a product of the BFloat16 bytes reads. Under fused_kernels the Float32 readers took the value before its rounding (widen
round 6) while the plugin's own kernels and generated kernels read the rounded bytes: max's gradient compared the unrounded values with a max
of the rounded ones, no element of a row was its max, and 0 / 0 made the chess step's weights NaN (SkeinApp; fusion off here)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_FUSE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Cast, Equal, Graph, Input, MatMul, Max, Mul, Project, Sum};
$R = 256; $K = 8;
$xs = []; for ($i = 0; $i < $R * $K; $i++) $xs[] = sin($i * 0.917) * 3.0 + 0.001 * ($i % 7);
$eye = []; for ($i = 0; $i < $K; $i++) for ($j = 0; $j < $K; $j++) $eye[] = $i === $j ? 1.0 : 0.0;
$v = ['x' => Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$R, $K])];
$x = new Input('x', DType::Float32, [$R, $K]);
$c = new Mul(new Cast($x, DType::BFloat16), 1.37);   /* (an element-wise operation of BFloat16: computed in Float32, then rounded) */
$e = new Cast(Buffer::fromString(pack('g*', ...$eye))->view(DType::Float32, [$K, $K]), DType::BFloat16);
$m = new Max(new MatMul($c, $e), -1, true);           /* (the max of the rounded bytes, as a product reads them) */
$count = new Sum(new Cast(new Equal($c, $m), DType::Float32), -1);
$g = new Graph(['count' => $count]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], fusedKernels: true);
$got = array_values(unpack('g*', $p->compute($g, $v)[0]->to(CpuDevice::get())->buffer->toString()));
$want = array_values(unpack('g*', (new Project(backend: 'reference'))->compute($g, $v)[0]->to(CpuDevice::get())->buffer->toString()));
$none = count(array_filter($got, fn($n) => $n < 1));
echo $none ? "$none rows without their max\n" : "every row holds its max\n";
echo $got == $want ? "the reference's counts\n" : "counts differ from the reference\n";
?>
--EXPECT--
every row holds its max
the reference's counts
