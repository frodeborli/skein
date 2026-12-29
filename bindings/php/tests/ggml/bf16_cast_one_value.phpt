--TEST--
ggml-cuda (compiler 4): a value rounded to BFloat16 that a node stores and reads in its bytes is the rounded value for every reader, as in
PyTorch: the readers that compute in Float32 read it rounded too. Under fused_kernels they read the Float32 before the rounding (widen round 6)
while the plugin's kernels and generated kernels read the rounded bytes: one stored value read two ways. The chess step's log softmax kernel took
its max over the rounded logits while max's gradient compared the unrounded ones with it, no element of a row was its max, and 0 / 0 made the
weights NaN (SkeinApp). Here (fusion off) a transposed copy reads c's bytes and widens them, c's Float32 cast reads it in Float32: they
must agree to the bit; and x == max(x) holds in every row, with the reference's counts
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
SKEIN_FUSE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Cast, Equal, Graph, Input, MatMul, Max, Mul, Permute, Project, Sub, Sum};
$R = 256; $K = 8;
$xs = []; for ($i = 0; $i < $R * $K; $i++) $xs[] = sin($i * 0.917) * 3.0 + 0.001 * ($i % 7);
$eye = []; for ($i = 0; $i < $K; $i++) for ($j = 0; $j < $K; $j++) $eye[] = $i === $j ? 1.0 : 0.0;
$v = ['x' => Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$R, $K])];
$x = new Input('x', DType::Float32, [$R, $K]);
$c = new Mul(new Cast($x, DType::BFloat16), 1.37);   /* (an element-wise operation of BFloat16: computed in Float32, then rounded) */
$e = new Cast(Buffer::fromString(pack('g*', ...$eye))->view(DType::Float32, [$K, $K]), DType::BFloat16);
$m = new Max(new MatMul($c, $e), -1, true);           /* (the max of the rounded bytes, as a product reads them) */
$count = new Sum(new Cast(new Equal($c, $m), DType::Float32), -1);
/* (c's bytes transposed and widened; c widened (its Float32 readers' value) and transposed: the same values, to the bit) */
$d = new Sub(new Cast(new Permute($c, [1, 0]), DType::Float32), new Permute(new Cast($c, DType::Float32), [1, 0]));
$g = new Graph(['count' => $count, 'd' => $d]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], fusedKernels: true);
$r = $p->compute($g, $v);
$got = array_values(unpack('g*', $r[0]->to(CpuDevice::get())->buffer->toString()));
$diff = array_values(unpack('g*', $r[1]->to(CpuDevice::get())->buffer->toString()));
$want = array_values(unpack('g*', (new Project(backend: 'reference'))->compute($g, $v)[0]->to(CpuDevice::get())->buffer->toString()));
$none = count(array_filter($got, fn($n) => $n < 1));
echo $none ? "$none rows without their max\n" : "every row holds its max\n";
$off = count(array_filter($diff, fn($x) => $x != 0.0));
echo $off ? "$off of " . count($diff) . " values differ between c's bytes and its Float32 cast\n" : "c's bytes and its Float32 cast agree\n";
echo $got == $want ? "the reference's counts\n" : "counts differ from the reference\n";
?>
--EXPECT--
every row holds its max
c's bytes and its Float32 cast agree
the reference's counts
