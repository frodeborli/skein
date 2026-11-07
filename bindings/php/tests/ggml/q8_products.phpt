--TEST--
ggml: a product of a Q8_1 activation (quantize(), llama.cpp's numerics) with a block-quantised weight equals the reference backend's dequantise-then-multiply within relative 1e-3 on every device (ggml's integer products on CUDA and the CPU, the dequantised activation elsewhere), for Q8_0, Q4_K, Q5_K and Q6_K weights, one, three and twelve rows
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{quantized, quantize, cast, matmul, permute_dims};

$K = 512; $N = 64;
$fmts = ['q8_0' => [32, 34, [0]], 'q4_k' => [256, 144, [0, 2]], 'q5_k' => [256, 176, [0, 2]], 'q6_k' => [256, 210, [208]]];
foreach ($fmts as $f => [$bs, $bb, $scales]) {
    mt_srand(5);
    $nb = $N * $K / $bs;
    $bytes = '';
    for ($i = 0; $i < $nb * $bb; $i++) $bytes .= chr(mt_rand(0, 255));
    for ($b = 0; $b < $nb; $b++) foreach ($scales as $o) $bytes[$b * $bb + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 scales
    $w = quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $f, [$N, $K]);
    foreach ([1, 3, 12] as $T) {
        $x = nop_rand([$T, $K], 2);
        $g = new Graph(['y' => matmul(cast(quantize(new Input('x', DType::Float32, [$T, $K])), DType::Float32), permute_dims(cast($w, DType::Float32), [1, 0]))]);
        $want = nop_flat($g->withBackend('reference')->compute(['x' => $x])[0]);
        $m = max(array_map('abs', $want));
        $bad = [];
        foreach (Skein\backends()['ggml'] as $name) {
            $got = nop_flat($g->withBackend('ggml', ['device' => $name])->compute(['x' => $x])[0]);
            $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
            if (!($d <= 1e-3 * $m)) $bad[] = "$name differs by $d of $m";
        }
        echo "$f T=$T: ", $bad ? implode('; ', $bad) : 'every device within 1e-3', "\n";
    }
}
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
