--TEST--
ggml (ternary round 2): silu(x Wg) * (x Wu) of Q4_K weights under llama.cpp's numerics (the Q8_1 activation), 64 and 512 rows: within relative 1e-3 of the reference backend on every device (ggml-cpu 1e-2: since archs round 10 its own Q8_K activation, llama.cpp's CPU product). On ggml-cuda the gate and up products and their GLU are one MMQ kernel: the plan counts the uses of its values again after it reorders its graph (the views that keep a fused kernel's operands allocated were counted as readers of the products, and ggml fused nothing: 32 GLU kernels of their own in Llama 3.1 8B's prefill)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized, Silu};

$K = 512; $N = 2048;
$weight = function (int $seed) use ($K, $N) {
    mt_srand($seed);
    $nb = $N * $K / 256;
    $bytes = '';
    for ($i = 0; $i < $nb * 144; $i++) $bytes .= chr(mt_rand(0, 255));
    for ($b = 0; $b < $nb; $b++) foreach ([0, 2] as $o) $bytes[$b * 144 + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 scales
    return new Permute(new Cast(new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$N, $K]), DType::Float32), [1, 0]);
};
$wg = $weight(3); $wu = $weight(4);
foreach ([64, 512] as $T) {
    $xa = new Cast(new Cast(new Input('x', DType::Float32, [$T, $K]), 'q8_1'), DType::Float32);
    $g = new Graph(['y' => new Silu(new MatMul($xa, $wg)) * new MatMul($xa, $wu)]);
    $x = nop_rand([$T, $K], 2);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
    $m = max(array_map('abs', $want));
    $bad = [];
    foreach (Skein\backends()['ggml'] as $name) {
        $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name], numerics: 'llama.cpp'))->compute($g, ['x' => $x])[0]);
        $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
        /* (archs round 10) ggml-cpu runs Q4_K with its own Q8_K activation under these numerics, llama.cpp's CPU product: within 1e-2 */
        $tol = str_starts_with($name, 'ggml-cpu') ? 1e-2 : 1e-3;
        if (!($d <= $tol * $m)) $bad[] = "$name differs by $d of $m";
    }
    echo "T=$T: ", $bad ? implode('; ', $bad) : 'every device within its tolerance', "\n";
}
?>
--EXPECT--
T=64: every device within its tolerance
T=512: every device within its tolerance
