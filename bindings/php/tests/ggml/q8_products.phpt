--TEST--
ggml: a product of a Q8_1 activation (quantize(), llama.cpp's numerics) with a block-quantised weight equals the reference backend's dequantise-then-multiply within relative 1e-3 on every device (ggml's integer products on CUDA and the CPU, the dequantised activation elsewhere), for Q8_0, Q4_K, Q5_K and Q6_K weights, one, three and twelve rows; the same with the plan option mmq_from=<type>:1 (ggml-cuda: MMQ from one row, the activation padded to 9 rows); two Float32 products of one weight in a plan (it is dequantised once) equal the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 512; $N = 64;
$fmts = ['q8_0' => [32, 34, [0]], 'q4_k' => [256, 144, [0, 2]], 'q5_k' => [256, 176, [0, 2]], 'q6_k' => [256, 210, [208]]];
foreach ($fmts as $f => [$bs, $bb, $scales]) {
    mt_srand(5);
    $nb = $N * $K / $bs;
    $bytes = '';
    for ($i = 0; $i < $nb * $bb; $i++) $bytes .= chr(mt_rand(0, 255));
    for ($b = 0; $b < $nb; $b++) foreach ($scales as $o) $bytes[$b * $bb + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 scales
    $w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $f, [$N, $K]);
    foreach ([1, 3, 12] as $T) {
        $x = nop_rand([$T, $K], 2);
        $g = new Graph(['y' => new MatMul(new Cast(new Cast(new Input('x', DType::Float32, [$T, $K]), 'q8_1'), DType::Float32), new Permute(new Cast($w, DType::Float32), [1, 0]))]);
        $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
        $m = max(array_map('abs', $want));
        $bad = [];
        foreach (Skein\backends()['ggml'] as $name) {
            $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, ['x' => $x])[0]);
            $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
            if (!($d <= 1e-3 * $m)) $bad[] = "$name differs by $d of $m";
            $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name, 'mmq_from' => preg_replace('/_k$/', '_K', $f) . ':1']))->compute($g, ['x' => $x])[0]);
            $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
            if (!($d <= 1e-3 * $m)) $bad[] = "$name with mmq_from differs by $d of $m";
        }
        echo "$f T=$T: ", $bad ? implode('; ', $bad) : 'every device within 1e-3', "\n";
    }
}
$xi = new Input('x', DType::Float32, [3, $K]);
$wt = new Permute(new Cast($w, DType::Float32), [1, 0]);
$g = new Graph(['y' => new MatMul($xi, $wt) + new MatMul($xi * 2.0, $wt)]);
$x = nop_rand([3, $K], 3);
$want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
$m = max(array_map('abs', $want));
$bad = [];
foreach (Skein\backends()['ggml'] as $name) {
    $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, ['x' => $x])[0]);
    $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
    if (!($d <= 2e-3 * $m)) $bad[] = "$name differs by $d of $m";
}
echo "two Float32 products of one weight: ", $bad ? implode('; ', $bad) : 'every device within 2e-3', "\n";
?>
--EXPECT--
q8_0 T=1: every device within 1e-3
q8_0 T=3: every device within 1e-3
q8_0 T=12: every device within 1e-3
q4_k T=1: every device within 1e-3
q4_k T=3: every device within 1e-3
q4_k T=12: every device within 1e-3
q5_k T=1: every device within 1e-3
q5_k T=3: every device within 1e-3
q5_k T=12: every device within 1e-3
q6_k T=1: every device within 1e-3
q6_k T=3: every device within 1e-3
q6_k T=12: every device within 1e-3
two Float32 products of one weight: every device within 2e-3
