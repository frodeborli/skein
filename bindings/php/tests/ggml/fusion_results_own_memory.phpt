--TEST--
ggml: each result of a generated kernel is a value of its own (compiler round 6). A residual sum and the norm that reads it are one kernel of several results: the sum is read again many operations later, the norm at once, its Float16 copy is a result of another element size. The results were views of one node, alive until the last reader of any (and of one element size): the group was refused by fusion's memory rule in every decode step and prompt's run, 165 launches of 760 a token of Qwen3-0.6B. Now the kernel is formed under the rule, holds no more than the unfused nodes, and computes the reference's values; a kernel of several results and as many operands as an own node has sources runs as its operations
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_VULKAN_KERNELS=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Cast, Graph, Input, MatMul, Project, RmsNorm, Tanh, Transpose};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$D = 256;
$W = fn(float $s) => new Transpose($T32(array_map(fn($v) => $v * 0.05, $F($D * $D, $s)), [$D, $D]));
$graph = function (int $extra) use ($D, $T32, $F, $W) {
    $x = new Input('x', DType::Float32, ['seq', $D]); $r = new Input('r', DType::Float32, ['seq', $D]);
    $s = $x + $r;                                             // the residual sum: read by the norm, and by the last add
    for ($i = 0; $i < $extra; $i++) $s = $s + new Input("e$i", DType::Float32, ['seq', $D]);   // (more operands of the group)
    $n = new RmsNorm($s, $T32($F($D, 2.0), [$D]), 1e-6);      // read at once by the product
    $h = new MatMul($n, $W(3.0));
    for ($i = 0; $i < 6; $i++) $h = new MatMul(new Tanh($h), $W(4.0 + $i));   // many values made while the sum waits
    return new Graph(['out' => $s + $h, 'half' => new Cast($n, DType::Float16)]);
};
$vals = fn($t) => $t->dtype === DType::Float16 ? array_values(unpack('g*', array_values((new Project(backend: 'reference'))->compute(new Graph(['v' => new Cast($t->to(CpuDevice::get()), DType::Float32)]), []))[0]->buffer->toString())) : array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$bad = []; $seen = 0;
foreach ([0, 4] as $extra) {
    $g = $graph($extra);
    foreach ([1, 5, 64] as $T) {
        $in = ['x' => $T32($F($T * $D, 1.0), [$T, $D]), 'r' => $T32($F($T * $D, 5.0), [$T, $D])];
        for ($i = 0; $i < $extra; $i++) $in["e$i"] = $T32($F($T * $D, 6.0 + $i), [$T, $D]);
        $ref = (new Project(backend: 'reference'))->compute($g, $in);
        foreach (Skein\backends()['ggml'] as $d) {
            if (!str_starts_with($d, 'ggml-cuda') && !(str_starts_with($d, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) continue;
            $bytes = [];
            foreach (['1', '0'] as $fuse) {
                putenv("SKEIN_FUSE=$fuse");
                $p = new Project(backend: 'ggml', options: ['device' => $d]);
                $out = $p->compute($g, $in);
                $rn = 0;
                foreach ($p->stats($g)['plans'] as $pl) { $rn = max($rn, $pl['backend_info']['gen_result_nodes'] ?? 0); $bytes[$fuse] = $pl['backend_info']['graph_bytes'] ?? -1; }
                if ($fuse === '1' && !$extra) { if ($rn < 2) $bad[] = "$d T=$T: no generated kernel of several results ran"; else $seen++; }
                if ($fuse === '1' && $extra && $rn) $bad[] = "$d T=$T: a kernel of several results and 9 operands ran ($rn result nodes)";
                foreach ($ref as $k => $t) {
                    $a = $vals($out[$k]); $q = $vals($t); $m = 0.0;
                    if (count($a) !== count($q)) { $bad[] = "$d T=$T $k: " . count($a) . " values, not " . count($q); continue; }
                    foreach ($a as $i => $v) $m = max($m, abs($v - $q[$i]) / max(1.0, abs($q[$i])));
                    if (!($m <= 2e-3)) $bad[] = "$d T=$T fuse=$fuse extra=$extra $k: $m from the reference";
                }
            }
            if (!$extra && !($bytes['1'] <= $bytes['0'])) $bad[] = "$d T=$T: fused holds {$bytes['1']} bytes, unfused {$bytes['0']}";
        }
    }
}
putenv('SKEIN_FUSE');
echo $bad ? implode("\n", $bad) : ($seen ? 'as the reference; fused holds no more' : 'no kernel seen'), "\n";
?>
--EXPECT--
as the reference; fused holds no more
