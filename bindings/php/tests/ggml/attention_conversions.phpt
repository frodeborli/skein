--TEST--
ggml-cuda (compiler 4): attention and its gradient on BFloat16 q, k, v and dy at 'medium' (autocast's activations), the plugin's BFloat16 kernels: the translation makes no conversion of its own for them (backend_info lowering_conversions_by has no attention or attention_grad), and the values are the reference backend's within torch's BFloat16 error. Their Float32 copies of q (and of k, v and dy for the gradient) were made first for the decomposition, which the kernels do not read: Qwen3-0.6B's step counted 28 and 112 of them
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
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Sum};
mt_srand(3);
[$B, $Hq, $Hk, $T, $D] = [2, 4, 2, 128, 64];
$in = ['q' => vis_rand([$B, $Hq, $T, $D]), 'k' => vis_rand([$B, $Hk, $T, $D]), 'v' => vis_rand([$B, $Hk, $T, $D]), 'r' => vis_rand([$B, $Hq, $T, $D])];
$I = [];
foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$b16 = fn($x) => new Cast($x, DType::BFloat16);
$o = new Attention($b16($I['q']), $b16($I['k']), $b16($I['v']), null, null, true);
$g = new Graph(['y' => new Cast($o, DType::Float32)] + Skein\grad(new Sum(new Mul(new Cast($o, DType::Float32), $I['r'])), ['dq' => $I['q'], 'dk' => $I['k'], 'dv' => $I['v']]));
$want = array_map('vis_flat', (new Project(backend: 'reference'))->compute($g, $in));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
$got = array_map('vis_flat', $p->compute($g, $in));
$bad = [];
foreach ($want as $k => $w) {
    $sc = max(1e-30, max(array_map('abs', $w))); $d = 0.0;
    foreach ($w as $e => $x) $d = max($d, is_nan($got[$k][$e]) ? INF : abs($x - $got[$k][$e]));
    if (!($d <= 1e-2 * $sc)) $bad[] = sprintf('result %s %.3g of the largest', $k, $d / $sc);
}
$by = []; $kern = ['attn_bf16' => 0, 'attn_grad_bf16' => 0];
foreach ($p->stats($g)['plans'] as $pl) foreach ($pl['backend_info']['lowering_conversions_by'] ?? [] as $op => $n) $by[$op] = ($by[$op] ?? 0) + $n;
$plan = $p->plan($g);
array_walk_recursive($plan, function ($v, $k) use (&$kern) { if (isset($kern[$k])) $kern[$k] += $v; });
echo $bad ? implode(', ', $bad) : "the reference's values", "\n";
printf("the translation's own conversions: attention %d, attention_grad %d\n", $by['attention'] ?? 0, $by['attention_grad'] ?? 0);
printf("the BFloat16 kernels: %s\n", $kern['attn_bf16'] >= 1 && $kern['attn_grad_bf16'] >= 1 ? 'both' : json_encode($kern));
?>
--EXPECT--
the reference's values
the translation's own conversions: attention 0, attention_grad 0
the BFloat16 kernels: both
