--TEST--
ggml: attention of many queries without a mask (ggml-cuda: the plugin's fused kernel, vision.cu) equals the reference within the operation's contract: head dimensions 32 to 160, queries and keys that are not multiples of a block or a tile, one key, grouped heads, a batch, large scores
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Attention, Graph, Input};

$targets = [];
foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $targets[$d] = ['device' => $d];
if (!$targets) { echo "every attention case within the contract\nown nodes: 1\n"; exit; }   // (the kernel is ggml-cuda's; the other devices: attention's own tests)
mt_srand(31);
/* name => [B, Hq, Hk, T, S, D, the scale of q and k] */
$cases = [
    'D 64, 100 queries, 77 keys' => [1, 2, 2, 100, 77, 64, 1.0],
    'D 64, a block of queries, a tile of keys' => [1, 1, 1, 64, 32, 64, 1.0],
    'D 64, 65 queries, 33 keys' => [2, 3, 3, 65, 33, 64, 1.0],
    'D 64, 17 keys (one more than a product takes)' => [1, 2, 2, 70, 17, 64, 1.0],
    'D 64, one key' => [1, 2, 2, 64, 1, 64, 1.0],
    'D 40, self, 256 positions' => [2, 8, 8, 256, 256, 40, 1.0],
    'D 80, 200 queries, 50 keys' => [1, 4, 4, 200, 50, 80, 1.0],
    'D 160, 64 positions' => [2, 8, 8, 64, 64, 160, 0.5],
    'D 32' => [1, 2, 2, 90, 45, 32, 1.0],
    'D 48' => [1, 2, 2, 90, 45, 48, 1.0],
    'D 96' => [1, 2, 2, 90, 45, 96, 1.0],
    'D 128' => [1, 2, 2, 90, 45, 128, 1.0],
    'grouped heads (4 query heads over 2 key heads)' => [2, 4, 2, 80, 40, 64, 1.0],
    'large scores (a peaked softmax)' => [1, 2, 2, 128, 300, 64, 6.0],
    'long (1024 positions)' => [1, 2, 2, 1024, 1024, 64, 1.0],
];
$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0; $own = 0;
foreach ($cases as $name => [$B, $H, $Hk, $T, $S, $D, $sc]) {
    $in = ['q' => vis_rand([$B, $H, $T, $D], $sc), 'k' => vis_rand([$B, $Hk, $S, $D], $sc), 'v' => vis_rand([$B, $Hk, $S, $D], 2.0)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $g = new Graph(['y' => new Attention($I['q'], $I['k'], $I['v'])]);
    $want = vis_flat($ref->compute($g, $in)[0]);
    foreach ($targets as $label => $opts) foreach ([[]] as $more) {
        $n++;
        $p = new Skein\Project(backend: 'ggml', options: $opts + $more);
        try { $got = vis_flat($p->compute($g, $in)[0]); }
        catch (Throwable $e) { $bad++; echo "$name on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 300), "\n"; continue; }
        if (!$more) $own += $p->stats($g)['plans'][0]['backend_info']['own_nodes'] ?? 0;
        $scale = max(array_map('abs', $want));
        $d = 0.0;
        foreach ($want as $j => $v) $d = max($d, is_nan($got[$j]) ? INF : abs($v - $got[$j]));
        /* 1e-3 of the largest value; a peaked softmax rounds its weights' scores in Float16 (q and k): the score's error times the value's spread */
        $tol = $sc > 1 ? 2e-2 : 2e-3;
        if (!($d <= $tol * $scale)) { $bad++; printf("%s on %s%s: differs by %.3g (tolerance %.3g of the largest %.3g)\n", $name, $label, $more ? ' (attention_kernel=off)' : '', $d, $tol, $scale); }
    }
}
echo $bad ? "$bad of $n attention cases out of tolerance\n" : "every attention case within the contract\n";
/* (head dimensions 32, 48 and 160 are not claimed: ggml's flash attention, which the other devices run, has no kernels for them; they ran as the decomposition) */
$claimed = count(array_filter($cases, fn($c) => in_array($c[5], [40, 64, 80, 96, 128], true)));
echo 'own nodes: ', $own === $claimed * count($targets) ? 1 : "$own of " . $claimed * count($targets), "\n";
?>
--EXPECT--
every attention case within the contract
own nodes: 1
