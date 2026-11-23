--TEST--
ggml-cuda, round 93: the plugin's own decode attention over slot pools (attn_decode.cu: each row's keys and values read in its slot up to its filled length, the key head once for its query heads, split-KV with a fold) agrees with the reference backend within attention's contract (1e-3) and with attn_decode=off: rows of uneven lengths (one of length 1), GQA (6 and 4 query heads a key head), head dimensions 256, 128 and 64, T = 1 and 4, Float16 and Float32 pools, both cache layouts, a window, caches long enough for several key stretches; the own node is in the plan
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, AttentionKv, Cast};

function ad_rand(array $s, DType $dt, int $seed) { mt_srand($seed); $t = Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, array_product($s)))))->view(DType::Float32, $s); return $dt === DType::Float32 ? $t : (new Cast($t, $dt))->compute(); }
function ad_i(array $v) { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]); }
function ad_flat($t): array { return iterator_to_array(new RecursiveIteratorIterator(new RecursiveArrayIterator((new Cast($t->to(Buffers\CpuDevice::get()), DType::Float32))->compute()->jsonSerialize())), false); }
$bad = []; $cases = 0; $own = 0;
$ref = new Project(backend: 'reference');
$on = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$off = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'attn_decode' => 'off']);
// [H, Hk, D, slots, MAX, positions of the rows, their slots, T, layout, window, dtype]
$shapes = [
    [24, 4, 256, 6, 700, [699, 0, 350, 128, 5], [4, 0, 2, 5, 1], 1, 'heads', 0, DType::Float16],
    [24, 4, 256, 6, 700, [696, 0, 300, 127, 5], [4, 0, 2, 5, 1], 4, 'heads', 0, DType::Float16],
    [8, 2, 128, 4, 520, [519, 3, 0], [3, 0, 1], 1, 'positions', 0, DType::Float16],
    [8, 2, 128, 4, 520, [516, 3, 0], [3, 0, 1], 4, 'heads', 0, DType::Float32],
    [4, 4, 64, 3, 300, [299, 0], [2, 0], 1, 'heads', 40, DType::Float16],
    [4, 1, 64, 3, 300, [290, 7], [1, 2], 3, 'positions', 9, DType::Float32],
];
foreach ($shapes as $n => [$H, $Hk, $D, $S, $MAX, $pos, $sl, $T, $lay, $win, $dt]) {
    $B = count($pos);
    $cs = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
    $x = ['q' => ad_rand([$B, $T, $H * $D], $dt, 3 + $n), 'k' => ad_rand([$B, $T, $Hk * $D], $dt, 4), 'v' => ad_rand([$B, $T, $Hk * $D], $dt, 5), 'kp' => ad_rand($cs, $dt, 6), 'vp' => ad_rand($cs, $dt, 7)];
    $in = fn($name, $t) => new Input($name, $t->dtype, $t->shape->toArray());
    [$o] = array_values((new AttentionKv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('kp', $x['kp']), $in('vp', $x['vp']), new Input('pos', DType::Int64, ['batch']), $H, $Hk, null, $win, $lay, new Input('sl', DType::Int64, ['batch'])))->results);
    $g = new Graph(['o' => $o]);
    $args = $x + ['pos' => ad_i($pos), 'sl' => ad_i($sl)];
    $O = ad_flat($ref->compute($g, $args)[0]);
    $A = ad_flat($on->compute($g, $args)[0]);
    $C = ad_flat($off->compute($g, $args)[0]);
    $e1 = $e2 = 0.0;
    foreach ($O as $i => $w) { $e1 = max($e1, abs($A[$i] - $w) / (1 + abs($w))); $e2 = max($e2, abs($A[$i] - $C[$i]) / (1 + abs($C[$i]))); }
    $cases++;
    if (!($e1 <= 1e-3)) $bad[] = "case $n: against the reference off by $e1";
    if (!($e2 <= 1e-3)) $bad[] = "case $n: against attn_decode=off off by $e2";
    foreach ($on->stats($g)['plans'] as $pl) $own += $pl['backend_info']['own_nodes'] ?? 0;
}
echo $bad ? implode("\n", $bad) : "$cases cases: within 1e-3 of the reference and of attn_decode=off", "\n";
echo $own >= $cases ? "the own node in every plan\n" : "own nodes: $own\n";
?>
--EXPECT--
6 cases: within 1e-3 of the reference and of attn_decode=off
the own node in every plan
