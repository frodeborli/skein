--TEST--
ggml-cuda (compiler 4): a training step's attention at every head size the plugin's attention kernels have (32, 48, 64, 128), as autocast runs it (a fused qkv product in BFloat16, split into heads, the attention, joined back, the gradients of the input and the weight): the forward and the gradient are the plugin's kernels and read q, k and v where they lie, with as many copies of views as at heads of 64. Heads of 32 and 48 (not ggml's flash attention's sizes) were refused by the plugin's claim, and the forward ran as its decomposition: q, k and v copied and widened, 5 copies a layer, a training step 30 % slower than torch
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, MatMul, Mul, Permute, Project, Reshape, Slice, Sum};
mt_srand(3);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
[$B, $T, $W] = [4, 64, 384];
$stats = [];
foreach ([[32, false], [48, false], [64, false], [128, false], [32, true], [64, true]] as [$D, $causal]) {
    $H = intdiv($W, $D);
    $v = ['x' => $f([$B, $T, $W]), 'w' => $f([$W, 3 * $W], 0.05), 'r' => $f([$B, $T, $W])];
    $x = new Input('x', DType::Float32, [$B, $T, $W]);
    $w = new Input('w', DType::Float32, [$W, 3 * $W]);
    $r = new Input('r', DType::Float32, [$B, $T, $W]);
    $qkv = new MatMul($x, $w);
    $head = fn(int $j) => new Permute(new Reshape(new Slice($qkv, [[null, null], [null, null], [$j * $W, ($j + 1) * $W]]), [$B, $T, $H, $D]), [0, 2, 1, 3]);
    $o = new Reshape(new Permute(new Attention($head(0), $head(1), $head(2), null, null, $causal), [0, 2, 1, 3]), [$B, $T, $W]);
    $g = new Graph(['y' => $o] + Skein\grad(new Sum(new Mul($o, $r)), ['dx' => $x, 'dw' => $w]));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = $p->compute($g, $v);
    $bi = $p->stats($g)['plans'][0]['backend_info'] ?? [];
    $plan = $p->plan($g); $kernels = 0;
    array_walk_recursive($plan, function ($val, $k) use (&$kernels) { if ($k === 'attn_bf16') $kernels += $val; });
    $finite = true;
    foreach ($got as $t) foreach (gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())) as $z) $finite = $finite && is_finite($z);
    $stats[] = [$D, $causal, $bi['view_copies'] ?? -1, $kernels, $finite];
}
$at64 = [];
foreach ($stats as [$D, $causal, $copies]) if ($D === 64) $at64[(int)$causal] = $copies;
foreach ($stats as [$D, $causal, $copies, $kernels, $finite]) {
    $bad = [];
    if ($kernels !== 2) $bad[] = "$kernels of the plugin's attention kernels (the forward and the gradient: 2)";
    if ($copies !== $at64[(int)$causal]) $bad[] = "$copies copies of views, at heads of 64 {$at64[(int)$causal]}";
    if (!$finite) $bad[] = 'a value not finite';
    echo "D=$D causal=" . (int)$causal . ': ', $bad ? implode(', ', $bad) : 'the plugin\'s kernels, q, k and v read where they lie', "\n";
}
?>
--EXPECT--
D=32 causal=0: the plugin's kernels, q, k and v read where they lie
D=48 causal=0: the plugin's kernels, q, k and v read where they lie
D=64 causal=0: the plugin's kernels, q, k and v read where they lie
D=128 causal=0: the plugin's kernels, q, k and v read where they lie
D=32 causal=1: the plugin's kernels, q, k and v read where they lie
D=64 causal=1: the plugin's kernels, q, k and v read where they lie
