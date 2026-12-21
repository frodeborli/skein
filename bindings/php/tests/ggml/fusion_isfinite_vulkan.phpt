--TEST--
ggml-vulkan (generated kernels as SPIR-V, Slang): IsFinite (x - x == 0) of a value a generated kernel computes flags an infinity (Slang folded x - x to 0 whatever the floating point mode, so every value was finite: a Float16 training step's loss scaler never skipped an overflowing step, and the weights turned to NaN); the kernel runs (gen_kernels), and the finite case is finite
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-vulkan')) $c = true; if (!$c) die('skip needs ggml-vulkan'); if (!getenv('SKEIN_PHPT_VULKAN_KERNELS')) die('skip the plugin has no generated kernels on ggml-vulkan'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_VULKAN_KERNELS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Cast, Clamp, Sigmoid, Equal};
$n = 2 * 300 * 601;
$e = new Input('e', DType::Float32, [2, 'seq', 601]);
$g1 = new Clamp($e, -1.0e30, 1.0e30);
$h = $g1 * new Sigmoid($g1 * 1.702) * ($e + 1.0);
$z = $h * 1.0e30;
$g = new Graph(['f' => new Cast(new Equal($z - $z, 0.0), DType::Float32)]);   // (IsFinite: x - x == 0)   // (h is 1e30 or so where e is infinite: times 1e30 overflows)
$bad = [];
foreach (['finite' => [0.5, 0], 'infinite' => [INF, 1]] as $name => [$val, $want]) {
    $a = array_fill(0, $n, 0.5); $a[777] = $val;
    $v = Buffer::fromString(pack('g*', ...$a))->view(DType::Float32, [2, 300, 601]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-vulkan:0']);
    $o = array_values($p->compute($g, ['e' => $v]));
    $flags = unpack('g*', $o[0]->to(CpuDevice::get())->buffer->toString());
    $zeros = count(array_filter($flags, fn($x) => $x == 0));
    $gen = 0; foreach ($p->stats($g)['plans'] as $pl) $gen += $pl['backend_info']['gen_kernels'];
    if ($gen < 1) $bad[] = "$name: no generated kernel ran";
    if ($zeros !== $want) $bad[] = "$name: $zeros values flagged non-finite, not $want";
}
echo $bad ? implode("\n", $bad) : 'an infinity is flagged, a finite value is not, in a generated kernel', "\n";
?>
--EXPECT--
an infinity is flagged, a finite value is not, in a generated kernel
