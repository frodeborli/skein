--TEST--
ggml (widen round 8): a checkpointed scan (activation checkpointing: the loop unrolled for a backend without a loop, the layers computed again in
the backward pass) whose body has attention runs attention and attention_grad as the plugin's kernels, within the reference. The stage's
decomposition was claimed under no policy (fused kernels off), so both ran as their decompositions over [B, H, T, T]: a LoRA step of Llama
3.2 1B with checkpointing took 0.84 s against 0.31 s without
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) return; die('skip no ggml-cuda device (the fused attention backward is a CUDA kernel)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, MatMul, Permute, Project, Reshape, Scan, Sum};
mt_srand(5);
[$B, $T, $H, $D, $L] = [2, 16, 2, 64, 3];
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$v = ['x' => $f([$B, $T, $H * $D]), 'w' => $f([$L, $H * $D, $H * $D], 0.1)];
$x = new Input('x', DType::Float32, [$B, $T, $H * $D]);
$w = new Input('w', DType::Float32, [$L, $H * $D, $H * $D]);
$heads = fn($e) => new Permute(new Reshape($e, [$B, $T, $H, $D]), [0, 2, 1, 3]);
$sc = new Scan(function (array $c, callable $row) use ($heads, $w, $B, $T, $H, $D) {
    $q = new MatMul($c['x'], $row($w));
    $a = new Attention($heads($q), $heads($c['x']), $heads($c['x']), causal: true);
    return [['x' => $c['x'] + new Reshape(new Permute($a, [0, 2, 1, 3]), [$B, $T, $H * $D])], []];
}, ['x' => $x], $L, checkpoint: true);
$y = $sc->carries['x'];
$g = new Graph(['y' => $y] + Skein\grad(new Sum($y * $y), ['dx' => $x, 'dw' => $w]));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
foreach (Skein\backends()['ggml'] as $d) {
    if (!str_starts_with($d, 'ggml-cuda')) continue;
    /* (compiler 4) pinned to the Float16 kernels it was written for, with their powers of two for v and dy: 'high' (its bound, 2e-3 of the largest
     * value, is tighter than BFloat16's error: at 'medium' attention runs BFloat16 as flash does, 2.6e-3 here, where torch's BFloat16 autocast is
     * 3.2e-3 for dx and 5.5e-3 for dw on these inputs; that case is attention_bf16.phpt's) */
    $p = new Project(backend: 'auto', options: ['devices' => ["ggml:$d"]], matmulPrecision: 'high');   // (placed: the stage's decomposition is where the policy was lost)
    $got = $p->compute($g, $v);
    $bad = [];
    foreach ($want as $k => $wv) {
        $h = gfd_flat($got[$k]->to(Buffers\CpuDevice::get()));
        $diff = 0.0; $big = 0.0;
        foreach ($wv as $e => $z) { $diff = max($diff, abs($z - $h[$e])); $big = max($big, abs($z)); }
        if (!($diff <= 2e-3 * max(1.0, $big))) $bad[] = sprintf('%s %.2g', $k, $diff);
    }
    $named = [];
    $st = $p->placement($g, $v)["ran"] ?? [];
    array_walk_recursive($st, function ($s, $k) use (&$named) { if (is_string($s) && preg_match('/^(attention(_grad)?): /', $s)) $named[] = $s; });
    $named = array_values(array_unique($named));
    sort($named);
    echo preg_replace('/:\d+$/', '', $d), ': ', $bad ? implode(', ', $bad) : 'within the reference', '; ', implode('; ', $named), "\n";
}
echo "done\n";
?>
--EXPECTF--
ggml-cuda: within the reference; attention: kernel (in a decomposition); attention_grad: kernel (in a decomposition)%A
done
