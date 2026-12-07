--TEST--
ggml: (archs round 8) a mixture's grouped expert product for every count of experts a token from 1 to 23, at 40 tokens, equals the reference's.
ggml-metal's grouped mul_mat_id has its map kernel for some counts only (kernel_mul_mm_id_map0_ne20_N: 1, 2, 4, 5, 6, 8, 10, 16, 22 in llama.cpp
1269cb1ff) and compiling the pipeline failed for the others (3: Gemma 4); the plugin reads the counts from the ggml sources it is built against
and runs any other count as one expert a row. A ggml that drops a count the plugin was built for fails here, on Metal, when the pipeline is made
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{BroadcastTo, Cast, Graph, Input, MatMul, Permute, Project, Quantized, Reshape, Softmax, Take, Topk};
mt_srand(12);
$E = 24; $N = 32; $K = 256; $T = 40;
$blocks = $E * $N * $K / 256;
$bytes = '';
for ($b = 0; $b < $blocks; $b++) {   // Q4_K blocks: d, dmin (small positive Float16), 12 bytes of scales, 128 bytes of 4-bit values
    $bytes .= pack('v', 0x2000 + mt_rand(0, 0x3ff)) . pack('v', 0x1c00 + mt_rand(0, 0x3ff));
    for ($i = 0; $i < 140; $i++) $bytes .= chr(mt_rand(0, 255));
}
$W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$E, $N, $K]);
$in = ['x' => nop_rand([1, $T, $K], 1.0), 'lg' => nop_rand([1, $T, $E], 3.0)];
$bad = [];
for ($k = 1; $k <= 23; $k++) {
    $lg = new Input('lg', DType::Float32, [1, $T, $E]); $x = new Input('x', DType::Float32, [1, $T, $K]);
    $top = new Topk(new Softmax($lg, -1), $k, -1);
    $idx = new Reshape($top->indices, [1, -1]);
    $xb = new Reshape(new BroadcastTo(new Reshape($x, [1, $T, 1, $K]), [1, $T, $k, $K]), [1, -1, 1, $K]);
    $a = new Cast(new Cast($xb, 'q8_1'), DType::Float32);
    $g = new Graph(['y' => new MatMul($a, new Permute(new Cast(new Take($W, $idx, 0), DType::Float32), [0, 1, 3, 2]))]);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        try {
            $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in)[0]);
            $diff = 0; $max = 0; foreach ($want as $i => $v) { $diff = max($diff, abs($v - $got[$i])); $max = max($max, abs($v)); }
            if ($diff > 0.004 * $max) $bad[] = sprintf('%s k=%d: differs by %.4g of %.4g', $d, $k, $diff, $max);
        } catch (Throwable $e) { $bad[] = "$d k=$k: " . get_class($e) . ': ' . $e->getMessage(); }
    }
}
echo $bad ? implode("\n", $bad) : 'every count on every device: ok', "\n";
?>
--EXPECT--
every count on every device: ok
