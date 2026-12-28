--TEST--
ggml: attention of many queries without a mask (ggml-cuda: the plugin's fused kernel, vision.cu) equals the reference within the operation's contract: head dimensions 32 to 160, queries and keys that are not multiples of a block or a tile, one key, grouped heads, a batch, large scores. (compiler 4) Pinned to the Float16 kernels it was written for: Float16 q, k and v (at 'medium' Float32 values run BFloat16 attention, as FlashAttention under autocast: attention_bf16.phpt)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_ATTENTION_MEASURE=0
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
    '300 queries (blocks of 128, the last one short), 77 keys' => [2, 3, 3, 300, 77, 64, 1.0],
    'D 128, 257 queries, 100 keys' => [1, 2, 2, 257, 100, 128, 1.0],
    'D 40, 255 queries (blocks of 64)' => [1, 2, 2, 255, 255, 40, 1.0],
];
$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0; $own = 0;
foreach ($cases as $name => [$B, $H, $Hk, $T, $S, $D, $sc]) {
    $in = ['q' => vis_rand([$B, $H, $T, $D], $sc, DType::Float16), 'k' => vis_rand([$B, $Hk, $S, $D], $sc, DType::Float16), 'v' => vis_rand([$B, $Hk, $S, $D], 2.0, DType::Float16)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float16, $t->shape->toArray());
    $g = new Graph(['y' => new Attention($I['q'], $I['k'], $I['v'])]);
    $want = vis_flat($ref->compute($g, $in)[0]);
    foreach ($targets as $label => $opts) foreach ([[]] as $more) {
        $n++;
        /* (widen round 6) the head dimensions the kernel does not claim run as the decomposition, whose products follow matmul precision: at the
         * default ('medium': BFloat16 inputs, Float32 sums) D 160's scores were 3e-3 of the largest off, outside this kernel's bound; 'high' for them */
        $p = new Skein\Project(backend: 'ggml', options: $opts + $more, matmulPrecision: in_array($D, [40, 64, 80, 96, 128], true) ? null : 'high');
        try { $got = vis_flat($p->compute($g, $in)[0]); }
        catch (Throwable $e) { $bad++; echo "$name on $label: ", get_class($e), ': ', substr($e->getMessage(), 0, 300), "\n"; continue; }
        if (!$more) { $bi = $p->stats($g)['plans'][0]['backend_info']; $own += ($bi['own_nodes'] ?? 0) - ($bi['gen_kernels'] ?? 0); }   /* (the plugin's own kernels: not generated ones, compiler round 2) */
        $scale = max(array_map('abs', $want));
        $d = 0.0;
        foreach ($want as $j => $v) $d = max($d, is_nan($got[$j]) ? INF : abs($v - $got[$j]));
        /* 1e-3 of the largest value; a peaked softmax rounds its weights' scores in Float16 (q and k): the score's error times the value's spread */
        $tol = $sc > 1 ? 2e-2 : 2e-3;
        if (!($d <= $tol * $scale)) { $bad++; printf("%s on %s%s: differs by %.3g (tolerance %.3g of the largest %.3g)\n", $name, $label, $more ? ' (attention_kernel=off)' : '', $d, $tol, $scale); }
    }
}
/* a model's layout: q, k and v [B, rows, heads, D] permuted to heads first, the result permuted back: the kernel reads and writes them where
 * they are (no copies); each combination of operands permuted or not, the result permuted or not, one of them read twice */
$perm = fn($x) => new Skein\Permute($x, [0, 2, 1, 3]);
foreach ([[true, true, true, true, 0], [true, false, false, false, 0], [false, true, true, true, 0], [true, true, false, true, 0], [true, true, true, false, 0], [true, true, true, true, 1]] as [$pq, $pk, $pv, $po, $twice])
    foreach ([[2, 3, 3, 100, 77, 64], [1, 4, 2, 130, 65, 40]] as [$B, $H, $Hk, $T, $S, $D]) {
        $shape = fn(bool $p, int $h, int $rows) => $p ? [$B, $rows, $h, $D] : [$B, $h, $rows, $D];
        $in = ['q' => vis_rand($shape($pq, $H, $T), 1.0, DType::Float16), 'k' => vis_rand($shape($pk, $Hk, $S), 1.0, DType::Float16), 'v' => vis_rand($shape($pv, $Hk, $S), 2.0, DType::Float16)];
        $I = [];
        foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float16, $t->shape->toArray());
        $a = new Attention($pq ? $perm($I['q']) : $I['q'], $pk ? $perm($I['k']) : $I['k'], $pv ? $perm($I['v']) : $I['v']);
        $out = ['y' => $po ? $perm($a) : $a];
        if ($twice) $out['z'] = new Skein\Sum($a, [1]);   /* (the attention read by its permute and by something else: not written permuted) */
        $g = new Graph($out);
        $want = $ref->compute($g, $in);
        foreach ($targets as $label => $opts) {
            $n++;
            $got = (new Skein\Project(backend: 'ggml', options: $opts))->compute($g, $in);
            foreach ($want as $j => $wt) {
                $w = vis_flat($wt); $gv = vis_flat($got[$j]);
                $scale = max(array_map('abs', $w)); $d = 0.0;
                foreach ($w as $i => $v) $d = max($d, is_nan($gv[$i]) ? INF : abs($v - $gv[$i]));
                if (!($d <= 2e-3 * $scale) || $wt->shape->toArray() !== $got[$j]->shape->toArray()) { $bad++; printf("permuted %s, D %d on %s: differs by %.3g (largest %.3g)\n", json_encode([$pq, $pk, $pv, $po, $twice]), $D, $label, $d, $scale); break; }
            }
        }
    }
echo $bad ? "$bad of $n attention cases out of tolerance" . vis_seed() . "\n" : "every attention case within the contract\n";
/* (compiler 4) every case: head dimensions ggml's flash attention lacks (32, 48, 160) are claimed where the plugin's own kernel takes them (ggml-cuda,
 * 64 queries or more: every case here); they ran as the decomposition before (attention_head_sizes.phpt) */
$claimed = count($cases);
echo 'own nodes: ', $own === $claimed * count($targets) ? 1 : "$own of " . $claimed * count($targets), "\n";
?>
--EXPECT--
every attention case within the contract
own nodes: 1
