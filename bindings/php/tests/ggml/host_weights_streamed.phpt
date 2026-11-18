--TEST--
ggml-cuda: the weights a plan makes on the host (here the dense Float32 weights of 4-bit products under exact numerics, 64 MB each) are made and uploaded one at a time: the host's peak while the plan is made stays near one such weight, not their sum. Regression (round 37): a 4-bit 27B's dense weights were all held at once, 59 GB, and the kernel's OOM killer took the process
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda (on ggml-cpu the weights live in host memory by design)');
if (!is_writable('/proc/self/clear_refs')) die('skip needs /proc/self/clear_refs'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\MatMulNbits;

$N = 4096; $K = 4096; $nb = $K / 32; $L = 8;
$kb = fn(string $f) => (int)preg_replace('/.*' . $f . ':\s+(\d+).*/s', '$1', file_get_contents('/proc/self/status'));
// ggml-cuda's context first (its host memory is not what is measured)
(new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute((new Graph(['y' => new Input('a', DType::Float32, [4]) * 2.0])), ['a' => Buffer::fromString(str_repeat("\0\0\x80\x3f", 4))->view(DType::Float32, [4])]);
mt_srand(3);
$x = new Input('x', DType::Float32, [1, $K]);
$outs = [];
for ($l = 0; $l < $L; $l++) {
    $q = Buffer::fromString(random_bytes($N * $K / 2), false)->view(DType::UInt4, [$N, $K]);
    $s = Buffer::fromString(str_repeat(pack('v', 0x2000 + $l), $N * $nb), false)->view(DType::Float16, [$N, $nb]);
    $z = Buffer::fromString(random_bytes($N * $nb / 2), false)->view(DType::UInt4, [$N, $nb]);
    $outs["y$l"] = new MatMulNbits($x, $q, $s, $z, $N, $K, 32);
}
$g = new Graph($outs);
$pg = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$base = $kb('VmRSS');
file_put_contents('/proc/self/clear_refs', '5');   // (VmHWM from now)
$r = $pg->compute($g, ['x' => Buffer::fromString(str_repeat("\0\0\x80\x3f", $K))->view(DType::Float32, [1, $K])]);
$peak = ($kb('VmHWM') - $base) / 1024;
$dense = $N * $K * 4 / 1048576;
echo count($r), " products\n";
echo $peak < 2.5 * $dense ? "peak below 2.5 dense weights\n" : sprintf("peak %.0f MB, one dense weight %.0f MB, all %.0f MB\n", $peak, $dense, $L * $dense);
?>
--EXPECT--
8 products
peak below 2.5 dense weights
