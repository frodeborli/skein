--TEST--
ggml-cuda (compiler 4): rope and its gradient between Float32 values and BFloat16 attention at 'medium' (Qwen3's q and k: the norm's scale in Float32, rope, attention on BFloat16; autocast's activations) make no conversion of their own: rope reads Float32 and writes the BFloat16 that attention reads, rope_grad reads attention_grad's BFloat16 gradient (the plugin's conversion_nodes as many as the same graph's without rope; Qwen3-0.6B's training step: 112 conversions a step, 28 layers of q and k each way, where torch.compile's Inductor writes the BFloat16 in the kernel of the rope). The values are the reference's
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
use Skein\{Arange, Attention, Cast, Graph, Input, Mul, Permute, Project, Rope, Sum};
mt_srand(5);
[$B, $Hq, $Hk, $T, $D] = [2, 4, 2, 128, 64];
$in = ['q' => vis_rand([$B, $T, $Hq, $D]), 'k' => vis_rand([$B, $T, $Hk, $D]), 'v' => vis_rand([$B, $Hk, $T, $D]), 'wq' => vis_rand([$D]), 'wk' => vis_rand([$D]), 'r' => vis_rand([$B, $Hq, $T, $D])];
$I = [];
foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$pos = new Arange(0, $T, 1, DType::Int64);
/* the graph with rope, and without it: the conversions rope's own (the plugin's passes that only change a value's dtype, backend_info conversion_nodes) */
$build = function (bool $rope) use ($I, $pos) {
    $qk = fn($x, $w) => $rope ? new Rope(new Permute(new Mul($x, $w), [0, 2, 1, 3]), $pos, 1000000.0) : new Permute(new Mul($x, $w), [0, 2, 1, 3]);   /* ([B, H, T, D]) */
    $o = new Attention($qk($I['q'], $I['wq']), $qk($I['k'], $I['wk']), new Cast($I['v'], DType::BFloat16), null, null, true);
    return new Graph(['y' => new Cast($o, DType::Float32)] + Skein\grad(new Sum(new Mul(new Cast($o, DType::Float32), $I['r'])), ['dq' => $I['q'], 'dk' => $I['k'], 'dv' => $I['v']]));
};
$bad = [];
$conv = [];
foreach ([true, false] as $rope) {
    $g = $build($rope);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $got = array_map('vis_flat', $p->compute($g, $in));
    if ($rope) {
        $want = array_map('vis_flat', (new Project(backend: 'reference'))->compute($g, $in));
        foreach ($want as $k => $w) {
            $sc = max(1e-30, max(array_map('abs', $w))); $d = 0.0;
            foreach ($w as $e => $x) $d = max($d, is_nan($got[$k][$e]) ? INF : abs($x - $got[$k][$e]));
            if (!($d <= 1e-2 * $sc)) $bad[] = sprintf('result %s %.3g of the largest', $k, $d / $sc);
        }
    }
    $conv[$rope] = 0;
    foreach ($p->stats($g)['plans'] as $pl) $conv[$rope] += $pl['backend_info']['conversion_nodes'] ?? 0;
}
echo $bad ? implode(', ', $bad) : "the reference's values", "\n";
/* (at most those of the graph without it: the rope writes the BFloat16 copy attention reads, the copy the graph without rope makes of its permuted value) */
echo "rope's own conversions: ", $conv[true] <= $conv[false] ? 'none' : $conv[true] - $conv[false], "\n";
?>
--EXPECT--
the reference's values
rope's own conversions: none
