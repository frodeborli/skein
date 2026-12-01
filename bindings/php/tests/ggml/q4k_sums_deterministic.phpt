--TEST--
ggml-cuda (round 100): with option q4k_mma_sums=ordered the plugin's own Q4_K product gives the same bits on every run (its K slices' sums added in a fixed order: the deterministic path); the default, atomicAdd (its order differs from run to run: Qwen3-8B Q4_K_M's logits differed by up to 0.5 between runs of one process; ordered costs 11 to 19% of decode at 8 and 16 sequences on a 3090, so it is not the default), is within 1e-5 of it
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute, Project, Quantized};

$K = 4096; $N = 2048;   // (16 K slices of a superblock: enough addends for their order to change the Float32 sum)
mt_srand(11);
$nb = $N * $K / 256;
$bytes = '';
for ($i = 0; $i < $nb * 144; $i++) $bytes .= chr(mt_rand(0, 255));
for ($b = 0; $b < $nb; $b++) foreach ([0, 2] as $o) $bytes[$b * 144 + $o + 1] = chr(mt_rand(0, 255) & 0x2B);   // small finite Float16 d and dmin
$w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$N, $K]);
$dev = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')))[0];
foreach ([4, 8, 16, 32] as $T) {
    $x = nop_rand([$T, $K], 3);
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$T, $K]), new Permute(new Cast($w, DType::Float32), [1, 0]))]);
    $runs = [];
    for ($r = 0; $r < 3; $r++) $runs[] = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev, 'q4k_mma_sums' => 'ordered']))->compute($g, ['x' => $x])[0]);
    $dense = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev, 'q4k_mma' => 'off']))->compute($g, ['x' => $x])[0]);
    $atomic = nop_flat((new Project(backend: 'ggml', options: ['device' => $dev]))->compute($g, ['x' => $x])[0]);   // (the default)
    $worst = 0.0; $m = 1e-30;
    foreach ($runs[0] as $i => $v) { $worst = max($worst, abs($atomic[$i] - $v)); $m = max($m, abs($v)); }
    echo "T=$T: ", $runs[0] === $runs[1] && $runs[1] === $runs[2] ? 'three runs bit-identical' : 'the runs differ',
        $runs[0] === $dense ? ' (NOT the own product)' : '', $worst / $m < 1e-5 ? ', the default within 1e-5' : ", the default off by " . ($worst / $m), "\n";
}
try { (new Project(backend: 'ggml', options: ['device' => $dev, 'q4k_mma_sums' => 'sometimes']))->compute($g, ['x' => $x]); echo "no error\n"; }
catch (Throwable $e) { echo str_contains($e->getMessage(), 'q4k_mma_sums is ordered or atomic') ? "a wrong value is refused\n" : $e->getMessage() . "\n"; }
?>
--EXPECT--
T=4: three runs bit-identical, the default within 1e-5
T=8: three runs bit-identical, the default within 1e-5
T=16: three runs bit-identical, the default within 1e-5
T=32: three runs bit-identical, the default within 1e-5
a wrong value is refused
