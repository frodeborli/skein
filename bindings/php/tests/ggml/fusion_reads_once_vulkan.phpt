--TEST--
ggml-vulkan (generated kernels as SPIR-V, Slang): generated kernels that read their operands once (compiler round 5): the reads of a row's elements in registers before the reductions and the stores (a row no multiple of the group's threads; two results of one sum, one stored before the other is computed), and several reductions a row whose elements are a multiple of 32 (joined warp by warp: sum and max; 48 elements a result: the loop of one thread, as before)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-vulkan')) $c = true; if (!$c) die('skip needs ggml-vulkan'); if (!getenv('SKEIN_PHPT_VULKAN_KERNELS')) die('skip the plugin has no generated kernels on ggml-vulkan'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE_MEMORY_RULE=0
SKEIN_FUSE=1
SKEIN_VULKAN_KERNELS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, RmsNorm, Tanh, Reshape, Sum, Max, Clamp};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$H = 384;
$x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
$o = new Input('o', DType::Float32, [1, 'seq', 100]);   // (100 elements a row: no multiple of the 32 threads)
$sum = new Add(new Tanh($x), $r);
$n = new RmsNorm($sum, $T32($F($H, 3.0), [$H]), 1e-6);
$heads = fn(int $h) => new Reshape(new Clamp(new Tanh($x) * 1.5, -1.2, 1.2), [1, -1, $h, intdiv($H, $h)]);   // (the Clamp: a graph of primitives only is not fused through a Project)
$cases = [
    'two' => ['n' => $n, 'next' => new Add($sum, new Mul($n, 0.5))],                               // one read, two results, the second after the first is stored
    'odd' => ['odd' => new RmsNorm(new Tanh($o) + 0.25, $T32($F(100, 7.0), [100]), 1e-6)],
    'q' => ['q' => new RmsNorm($heads(6), $T32($F(64, 5.0), [64]), 1e-6)],                         // 6 results of 64 a row
    'k' => ['k' => new RmsNorm($heads(3), $T32($F(128, 6.0), [128]), 1e-6)],                       // 3 results of 128
    's' => ['s' => new Mul($heads(4), new Sum($heads(4) * $heads(4), -1, true))],                  // 4 of 96: a sum
    'm' => ['m' => new Add($heads(12), new Max($heads(12), -1, true))],                            // 12 of 32: a max
    'w' => ['w' => new Mul($heads(8), new Sum($heads(8), -1, true))],                              // 8 of 48: no multiple of 32
];
$bad = [];
foreach ($cases as $name => $outs) foreach ([1, 5, 16] as $T) {
    $g = new Graph($outs);
    $in = array_intersect_key(['x' => $T32($F($T * $H, 1.0), [1, $T, $H]), 'r' => $T32($F($T * $H, 2.0), [1, $T, $H]), 'o' => $T32($F($T * 100, 4.0), [1, $T, 100])], $name === 'two' ? ['x' => 1, 'r' => 1] : ($name === 'odd' ? ['o' => 1] : ['x' => 1]));
    $ref = (new Project(backend: 'reference'))->compute($g, $in);
    foreach (Skein\backends()['ggml'] as $d) {
        if (!str_starts_with($d, 'ggml-vulkan')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $d]);
        $out = $p->compute($g, $in);
        $gen = 0;
        foreach ($p->stats($g)['plans'] as $pl) $gen = max($gen, $pl['backend_info']['gen_kernels'] ?? 0);
        if (!$gen) $bad[] = "$d T=$T $name: no generated kernel ran";
        foreach ($ref as $k => $t) {
            $a = unpack('g*', $out[$k]->to(CpuDevice::get())->buffer->toString()); $q = unpack('g*', $t->buffer->toString()); $m = 0.0;
            if (count($a) !== count($q)) { $bad[] = "$d T=$T $k: " . count($a) . " values, not " . count($q); continue; }
            foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
            if (!($m <= 2e-5)) $bad[] = "$d T=$T $k: $m from the reference";
        }
    }
}
echo $bad ? implode("\n", $bad) : 'as the reference; generated kernels ran', "\n";
?>
--EXPECT--
as the reference; generated kernels ran
