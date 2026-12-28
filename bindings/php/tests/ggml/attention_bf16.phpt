--TEST--
ggml-cuda (compiler 4, decision): at 'medium' (autocast's BFloat16 activations) attention and its gradient run as FlashAttention does under autocast: BFloat16 q, k, v (and dy), Float32 sums and online softmax, the probabilities rounded to BFloat16 for their products, no scales (no largest-magnitude pass of v or dy). The bounds are torch's: max |diff| / max |ref| of torch 2.x's BFloat16 scaled_dot_product_attention (flash) against the Float64 reference on the same shapes, measured on black (RTX PRO 6000) with compiler4/scratch/attn/cmp.py (forward: 0.0031 to 0.0047, the peaked softmax 0.046) and cmpg.py (causal, forward and dq, dk, dv: 0.0033 to 0.0051), times 1.5: 7e-3, 7e-2 peaked, 7.5e-3 the causal ones
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Attention, Graph, Input, Mul, Project, Sum};

$ref = new Project(backend: 'reference');
/* the plan's attention kernels: [BFloat16, Float16 with scales] */
$kinds = function (Project $p, Graph $g) {
    $plan = $p->plan($g); $b = 0; $s = 0;
    array_walk_recursive($plan, function ($v, $k) use (&$b, &$s) { if ($k === 'attn_bf16') $b += $v; if ($k === 'attn_scaled') $s += $v; });
    return [$b, $s];
};
$check = function (string $name, Graph $g, array $in, float $tol) use ($ref, $kinds) {
    $want = array_map('vis_flat', $ref->compute($g, $in));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = array_map('vis_flat', $p->compute($g, $in));
    $bad = [];
    foreach ($want as $k => $w) {
        $sc = max(1e-30, max(array_map('abs', $w))); $d = 0.0;
        foreach ($w as $e => $x) $d = max($d, is_nan($got[$k][$e]) ? INF : abs($x - $got[$k][$e]));
        if (!($d <= $tol * $sc)) $bad[] = sprintf('result %s %.3g of the largest (bound %.3g)', $k, $d / $sc, $tol);
    }
    [$b, $s] = $kinds($p, $g);
    if ($b < 1 || $s) $bad[] = "attention kernels: $b BFloat16, $s with scales";
    echo $name, ': ', $bad ? implode(', ', $bad) . vis_seed() : 'BFloat16 attention, within torch\'s error', "\n";
};
/* the forward: attention_many's shapes [B, Hq, Hk, T, S, D, the scale of q and k] */
foreach ([
    'D 64, 100 queries, 77 keys' => [1, 2, 2, 100, 77, 64, 1.0], 'D 64, 65 queries, 33 keys' => [2, 3, 3, 65, 33, 64, 1.0],
    'D 64, 17 keys' => [1, 2, 2, 70, 17, 64, 1.0], 'D 40, self, 256 positions' => [2, 8, 8, 256, 256, 40, 1.0],
    'D 80, 200 queries, 50 keys' => [1, 4, 4, 200, 50, 80, 1.0], 'D 96' => [1, 2, 2, 90, 45, 96, 1.0], 'D 128' => [1, 2, 2, 90, 45, 128, 1.0],
    'grouped heads' => [2, 4, 2, 80, 40, 64, 1.0], 'long (1024 positions)' => [1, 2, 2, 1024, 1024, 64, 1.0],
    'large scores (a peaked softmax)' => [1, 2, 2, 128, 300, 64, 6.0],
] as $name => [$B, $H, $Hk, $T, $S, $D, $sc]) {
    $in = ['q' => vis_rand([$B, $H, $T, $D], $sc), 'k' => vis_rand([$B, $Hk, $S, $D], $sc), 'v' => vis_rand([$B, $Hk, $S, $D], 2.0)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $check($name, new Graph(['y' => new Attention($I['q'], $I['k'], $I['v'])]), $in, $sc > 1 ? 7e-2 : 7e-3);
}
/* causal, keys as many as queries: the forward and the fused gradient, v's magnitude far from 1 both ways (BFloat16 has Float32's range: no scale) */
foreach ([[64, 2, 2, 130, 1.0], [64, 2, 2, 130, 1e6], [128, 2, 1, 96, 1e-6], [64, 4, 2, 128, 1.0]] as [$D, $Hq, $Hk, $T, $vs]) {
    $in = ['q' => vis_rand([2, $Hq, $T, $D]), 'k' => vis_rand([2, $Hk, $T, $D]), 'v' => vis_rand([2, $Hk, $T, $D], $vs), 'r' => vis_rand([2, $Hq, $T, $D])];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $o = new Attention($I['q'], $I['k'], $I['v'], null, null, true);
    $g = new Graph(['y' => $o] + Skein\grad(new Sum(new Mul($o, $I['r'])), ['dq' => $I['q'], 'dk' => $I['k'], 'dv' => $I['v']]));
    $check(sprintf('causal, D %d, %d over %d heads, %d positions, v x %g: y, dq, dk, dv', $D, $Hq, $Hk, $T, $vs), $g, $in, 7.5e-3);
}
?>
--EXPECT--
D 64, 100 queries, 77 keys: BFloat16 attention, within torch's error
D 64, 65 queries, 33 keys: BFloat16 attention, within torch's error
D 64, 17 keys: BFloat16 attention, within torch's error
D 40, self, 256 positions: BFloat16 attention, within torch's error
D 80, 200 queries, 50 keys: BFloat16 attention, within torch's error
D 96: BFloat16 attention, within torch's error
D 128: BFloat16 attention, within torch's error
grouped heads: BFloat16 attention, within torch's error
long (1024 positions): BFloat16 attention, within torch's error
large scores (a peaked softmax): BFloat16 attention, within torch's error
causal, D 64, 2 over 2 heads, 130 positions, v x 1: y, dq, dk, dv: BFloat16 attention, within torch's error
causal, D 64, 2 over 2 heads, 130 positions, v x 1.0e+6: y, dq, dk, dv: BFloat16 attention, within torch's error
causal, D 128, 2 over 1 heads, 96 positions, v x 1.0e-6: y, dq, dk, dv: BFloat16 attention, within torch's error
causal, D 64, 4 over 2 heads, 128 positions, v x 1: y, dq, dk, dv: BFloat16 attention, within torch's error
