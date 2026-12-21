--TEST--
ggml-vulkan (generated kernels): opt in with SKEIN_VULKAN_KERNELS=1 (each kernel splits ggml-vulkan's graph, slower than its own operations today); by default a fused group placed on ggml-vulkan runs as its operations (no generated kernel, explain() says why), with the variable on it runs as a generated kernel; the same values either way
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-vulkan')) $c = true; if (!$c) die('skip needs ggml-vulkan'); if (!getenv('SKEIN_PHPT_VULKAN_KERNELS')) die('skip the plugin has no generated kernels on ggml-vulkan'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Clamp, Sigmoid};
$H = 384;
$x = new Input('x', DType::Float32, [1, 'seq', $H]);
$g1 = new Clamp($x, null, 7.0);   // (a clamped gated activation: fused into one kernel, as in fusion_generated_vulkan)
$g = new Graph(['y' => $g1 * new Sigmoid($g1 * 1.702) * ($x + 1.0)]);
$a = []; for ($i = 0; $i < 5 * $H; $i++) $a[] = sin($i * 0.37);
$in = ['x' => Buffer::fromString(pack('g*', ...$a))->view(DType::Float32, [1, 5, $H])];
$vals = []; $bad = [];
foreach (['default' => null, 'on' => '1', 'off' => '0'] as $name => $v) {
    putenv($v === null ? 'SKEIN_VULKAN_KERNELS' : "SKEIN_VULKAN_KERNELS=$v");
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-vulkan:0']);
    $out = array_values($p->compute($g, $in));
    $vals[$name] = unpack('g*', $out[0]->to(CpuDevice::get())->buffer->toString());
    $gen = 0; foreach ($p->stats($g)['plans'] as $pl) $gen += $pl['backend_info']['gen_kernels'] ?? 0;
    $why = str_contains($p->explain($g), 'SKEIN_VULKAN_KERNELS=1 turns them on');
    if ($name === 'on') { if ($gen < 1) $bad[] = "on: no generated kernel ran"; if ($why) $bad[] = "on: explain() still says they are off"; }
    else { if ($gen !== 0) $bad[] = "$name: $gen generated kernels ran"; if (!$why) $bad[] = "$name: explain() does not say why"; }
}
putenv('SKEIN_VULKAN_KERNELS');
foreach (['on', 'off'] as $n) foreach ($vals['default'] as $i => $v) if (abs($v - $vals[$n][$i]) > 2e-5) { $bad[] = "$n: value $i differs"; break; }
echo $bad ? implode("\n", $bad) : 'off by default, on with SKEIN_VULKAN_KERNELS=1', "\n";
?>
--EXPECT--
off by default, on with SKEIN_VULKAN_KERNELS=1
