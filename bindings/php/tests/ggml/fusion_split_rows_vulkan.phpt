--TEST--
ggml-vulkan (generated kernels as SPIR-V, Slang): a fused element-wise kernel over few long rows (a clamped gated activation over [2, 300, 601]) is spread over several groups a row (backend_info gen_split), not one group of 256 threads a row; the results, with an element count a group's elements do not divide, are as the reference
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
use Skein\{Graph, Input, Project, Cast, Clamp, Sigmoid};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$R = 2; $T = 300; $H = 601;
$x = new Input('x', DType::Float32, [$R, 'seq', $H]);
$g1 = new Clamp($x, null, 7.0);
$ew = $g1 * new Sigmoid($g1 * 1.702) * ($x + 1.0);                                       // no reductions: split
$in = ['x' => $T32($F($R * $T * $H, 1.0), [$R, $T, $H])];
$f32 = fn($v) => array_values((new Project(backend: 'reference'))->compute(new Graph(['v' => new Cast($v, DType::Float32)]), []))[0];
$one = fn($r) => is_array($r) ? array_values($r)[0] : $r;
$bad = [];
foreach (['ew' => $ew] as $name => $e) {
    $inp = $in;
    $g = new Graph([$name => $e]);
    $ref = $one((new Project(backend: 'reference'))->compute($g, $inp));
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-vulkan')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $d]);
        $out = $one($p->compute($g, $inp));
        $split = 0; $gen = 0;
        foreach ($p->stats($g)['plans'] as $pl) { $split = max($split, $pl['backend_info']['gen_split'] ?? 0); $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0); }
        if ($gen < 1) $bad[] = "$name: no generated kernel";
        if ($split < 1) $bad[] = "$name: $split split kernels";
        $half = $ref->dtype === DType::BFloat16;
        $a = unpack('g*', ($half ? $f32($out->to(CpuDevice::get())) : $out->to(CpuDevice::get()))->buffer->toString());
        $q = unpack('g*', ($half ? $f32($ref) : $ref)->buffer->toString());
        $m = 0.0;
        if (count($a) !== count($q)) { $bad[] = "$name: " . count($a) . " values, not " . count($q); continue; }
        foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
        if ($m > ($half ? 1e-2 : 2e-5)) $bad[] = "$name: $m from the reference";
    }
}
echo $bad ? implode("\n", $bad) : 'split, and as the reference', "\n";
?>
--EXPECT--
split, and as the reference
