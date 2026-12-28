--TEST--
ggml: a result of a generated kernel of several results is read whatever view its reader takes of it (compiler round 7). Round 6 made each result a holder node before the kernel's node, read through a view that named the kernel's node as a second source; a reader that takes a view's memory by its root (a reshape of the plugin's) read the holder, the kernel's node was in no path to the outputs, and the result was never written. Seen as a grouped convolution's wrong values and NaN gradients (tools/diffops case 1011: the two groups' columns are two results of one kernel) and as NaN in what svd, pinv, lstsq, det and eigh order. A result is now a node that reads its kernel's node.
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_VULKAN_KERNELS=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Conv2d, Graph, Input, Project, Sum};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$vals = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
// a convolution of two groups: [2, 4, 6, 5] by [6, 2, 3, 3], padding 1; and its gradients
$x = new Input('x', DType::Float32, [2, 4, 6, 5]); $w = new Input('w', DType::Float32, [6, 2, 3, 3]); $b = new Input('b', DType::Float32, [6]);
$y = new Conv2d($x, $w, $b, 1, 1, 1, 2);
$loss = new Sum($y * $y);
$gr = Skein\grad($loss, ['w' => $w, 'x' => $x]);
$g = new Graph(['y' => $y, 'dw' => $gr['w'], 'dx' => $gr['x']]);
$in = ['x' => $T32($F(240, 1.0), [2, 4, 6, 5]), 'w' => $T32(array_map(fn($v) => $v * 0.3, $F(108, 2.0)), [6, 2, 3, 3]), 'b' => $T32($F(6, 3.0), [6])];
$ref = (new Project(backend: 'reference'))->compute($g, $in);
$bad = []; $seen = 0;
foreach (Skein\backends()['ggml'] as $d) {
    if (!str_starts_with($d, 'ggml-cuda') && !(str_starts_with($d, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) continue;
    /* (compiler 4) pinned to 'high': at the default 'medium' autocast computes the convolutions with BFloat16 operands, whose error on these values
     * is torch's own (torch's BFloat16 autocast: dw 0.096, dx 0.078 of this measure, compiler4/scratch/conv/frr.py), beyond this test's bound */
    $p = new Project(backend: 'ggml', options: ['device' => $d], matmulPrecision: 'high');
    $out = $p->compute($g, $in);
    foreach ($p->stats($g)['plans'] as $pl) $seen = max($seen, $pl['backend_info']['gen_result_nodes'] ?? 0);
    foreach ($ref as $k => $t) {
        $a = $vals($out[$k]); $q = $vals($t); $m = 0.0;
        if (count($a) !== count($q)) { $bad[] = "$d $k: " . count($a) . " values, not " . count($q); continue; }
        foreach ($a as $i => $v) $m = max($m, is_nan($v) ? INF : abs($v - $q[$i]) / max(1.0, abs($q[$i])));
        if (!($m <= 3e-2)) $bad[] = "$d $k: $m from the reference";   // (products at the default precision; the bug gave values wrong by 10 and more, and NaN)
    }
}
echo $bad ? implode("\n", $bad) : ($seen >= 2 ? 'as the reference' : 'no kernel of several results seen'), "\n";
?>
--EXPECT--
as the reference
