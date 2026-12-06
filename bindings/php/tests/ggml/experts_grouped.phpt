--TEST--
ggml: a mixture's chosen experts for many tokens (the router's top-k reshaped to ids, ggml's grouped mul_mat_id) with Q4_K blocks equal the reference's product of the dequantised Q8_1 activation within 0.1% of the largest value (round 4: given the original activation, ggml-cuda's MMQ for Q4_K was 0.9% off the definition)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{BroadcastTo, Cast, Graph, Input, MatMul, Permute, Project, Quantized, Reshape, Softmax, Take, Topk};
mt_srand(11);
$E = 8; $N = 64; $K = 512; $k = 3;
$blocks = $E * $N * $K / 256;
$bytes = '';
for ($b = 0; $b < $blocks; $b++) {   // Q4_K blocks: d, dmin (small positive Float16), 12 bytes of scales, 128 bytes of 4-bit values
    $bytes .= pack('v', 0x2000 + mt_rand(0, 0x3ff)) . pack('v', 0x1c00 + mt_rand(0, 0x3ff));
    for ($i = 0; $i < 140; $i++) $bytes .= chr(mt_rand(0, 255));
}
$W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$E, $N, $K]);
foreach ([1, 17, 100] as $T) {
    $lg = new Input('lg', DType::Float32, [1, $T, $E]); $x = new Input('x', DType::Float32, [1, $T, $K]);
    $top = new Topk(new Softmax($lg, -1), $k, -1);
    $idx = new Reshape($top->indices, [1, -1]);
    $xb = new Reshape(new BroadcastTo(new Reshape($x, [1, $T, 1, $K]), [1, $T, $k, $K]), [1, -1, 1, $K]);
    $a = new Cast(new Cast($xb, 'q8_1'), DType::Float32);
    $g = new Graph(['y' => new MatMul($a, new Permute(new Cast(new Take($W, $idx, 0), DType::Float32), [0, 1, 3, 2]))]);
    $in = ['x' => nop_rand([1, $T, $K], 1.0), 'lg' => nop_rand([1, $T, $E], 3.0)];
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in)[0]);
        $diff = 0; $max = 0; foreach ($want as $i => $v) { $diff = max($diff, abs($v - $got[$i])); $max = max($max, abs($v)); }
        echo "$d T=$T: ", $diff <= 0.001 * $max ? 'ok' : sprintf('differs by %.4g of %.4g', $diff, $max), "\n";
    }
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+ T=(1|17|100): ok\n?)+
