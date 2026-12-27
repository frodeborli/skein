--TEST--
ggml (compiler 4, item 1+4): gated_delta_rule, causal_conv1d and attention_kv of a flat token batch over slot pools, as a model's flat decoder writes them (the state taken from its pool, zero for a sequence at position 0, written back with set_rows), on ggml-cuda as the plugin's kernels (require_kernels; fusion had taken the state's where, and the claim had asked every device to be ggml-cuda) equal the reference backend's; on ggml-cuda each runs as the plugin's own kernel (no decomposition)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\DType;
use Skein\{AttentionKv, CausalConv1d, Equal, GatedDeltaRule, Graph, Input, Reshape, SetRows, Take, Where};

// four sequences in a flat row: 5 tokens from position 0 (a new sequence: its states start at zero), 1 from 7, a padding row of none (at the
// pools' spare row 4), 3 from 2; slots 2, 0, 4, 1 of 5
$lens = [5, 1, 0, 3]; $pos = [0, 7, 0, 2]; $slots = [2, 0, 4, 1];
$starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
[$N, $R, $S] = [end($starts), count($lens), 5];
$in = fn(string $n, $x) => new Input($n, $x->dtype, $x->shape->toArray());
$common = ['pos' => slots_i($pos), 'sl' => slots_i($slots), 'st' => slots_i($starts)];
[$P, $SL, $ST] = [new Input('pos', DType::Int64, [$R]), new Input('sl', DType::Int64, [$R]), new Input('st', DType::Int64, [$R + 1])];
$state = fn(Input $pool, int $nd) => new Where(new Reshape(new Equal($P, 0), [$R, ...array_fill(0, $nd - 1, 1)]), 0.0, new Take($pool, $SL, 0));
$close = function (array $a, array $b, float $tol): bool { if (count($a) !== count($b)) return false; foreach ($a as $i => $x) if (abs($x - $b[$i]) > $tol * (1 + abs($b[$i]))) return false; return true; };

$cases = [];
// gated_delta_rule: 2 key heads, 4 value heads, dk = dv = 16
[$Hk, $Hv, $d] = [2, 4, 16];
$x = ['q' => slots_rand([1, $N, $Hk, $d], DType::Float32, 1), 'k' => slots_rand([1, $N, $Hk, $d], DType::Float32, 2), 'v' => slots_rand([1, $N, $Hv, $d], DType::Float32, 3),
      'g' => (new Skein\Cast(slots_rand([1, $N, $Hv], DType::Float32, 4), DType::Float32) * 0.5 - 0.6)->compute(), 'b' => (new Skein\Cast(slots_rand([1, $N, $Hv], DType::Float32, 5), DType::Float32) * 0.4 + 0.5)->compute()];
$pool = fn() => slots_rand([$S, $Hv, $d, $d], DType::Float32, 6);
$pi = new Input('pool', DType::Float32, [$S, $Hv, $d, $d]);
[$o, $s2] = array_values((new GatedDeltaRule($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('g', $x['g']), $in('b', $x['b']), $state($pi, 4), starts: $ST))->results);
$cases['gated_delta_rule'] = [new Graph(['o' => $o, 'pool' => new SetRows($pi, $SL, $s2)]), $x, $pool, 1e-4];
// causal_conv1d: 4 taps over 256 channels, through silu
[$C, $K] = [256, 4];
$x = ['x' => slots_rand([1, $N, $C], DType::Float32, 7), 'w' => slots_rand([$C, $K], DType::Float32, 8)];
$cpool = fn() => slots_rand([$S, $C, $K - 1], DType::Float32, 9);
$pc = new Input('pool', DType::Float32, [$S, $C, $K - 1]);
[$y, $s2] = array_values((new CausalConv1d($in('x', $x['x']), $state($pc, 3), $in('w', $x['w']), true, $ST))->results);
$cases['causal_conv1d'] = [new Graph(['y' => $y, 'pool' => new SetRows($pc, $SL, $s2)]), $x, $cpool, 1e-5];
// attention_kv: 4 heads over 2 key heads of 64, a cache of 40 positions a slot
[$H, $Hk, $D, $MAX] = [4, 2, 64, 40];
$x = ['q' => slots_rand([1, $N, $H * $D], DType::Float32, 10), 'k' => slots_rand([1, $N, $Hk * $D], DType::Float32, 11), 'v' => slots_rand([1, $N, $Hk * $D], DType::Float32, 12)];
$kv = fn() => ['kp' => slots_rand([$S, $Hk, $MAX, $D], DType::Float32, 13), 'vp' => slots_rand([$S, $Hk, $MAX, $D], DType::Float32, 14)];
[$o, $k2, $v2] = array_values((new AttentionKv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), new Input('kp', DType::Float32, [$S, $Hk, $MAX, $D]), new Input('vp', DType::Float32, [$S, $Hk, $MAX, $D]),
    $P, $H, $Hk, null, 0, 'heads', $SL, starts: $ST))->results);
$cases['attention_kv'] = [new Graph(['o' => $o, 'kp' => $k2, 'vp' => $v2]), $x, $kv, 1e-3];

$devs = [];
foreach (Skein\backends()['ggml'] as $dv) if (str_starts_with($dv, 'ggml-cpu') || str_starts_with($dv, 'ggml-cuda')) $devs[preg_replace('/:\d+$/', '', $dv)] = $dv;
ksort($devs);
foreach ($cases as $name => [$g, $x, $pools, $tol]) {
    $args = fn() => $x + $common + (is_array($p = $pools()) ? $p : ['pool' => $p]);
    $want = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args()));
    foreach ($devs as $label => $dv) {
        // (on ggml-cuda: require_kernels, a decomposition an error. The count of own nodes said "the plugin's own kernel" while the where of the
        // state had become a generated kernel (an own node too) and the operation ran as its decomposition)
        $cuda = str_starts_with($label, 'ggml-cuda');
        $p = new Skein\Project(backend: 'ggml', options: ['device' => $dv] + ($cuda ? ['require_kernels' => true] : []));
        try { $got = array_map('slots_flat', $p->compute($g, $args())); }
        catch (\ValueError $e) { echo "$name $label: ", preg_replace('/ in stage .*/', '', $e->getMessage()), "\n"; continue; }
        $ok = true;
        foreach ($want as $k => $w) $ok = $ok && $close($got[$k], $w, $tol);
        echo "$name $label: ", $ok ? 'equal' : 'OFF', $cuda ? ', the plugin\'s own kernel' : '', "\n";
    }
}
?>
--EXPECT--
gated_delta_rule ggml-cpu: equal
gated_delta_rule ggml-cuda: equal, the plugin's own kernel
causal_conv1d ggml-cpu: equal
causal_conv1d ggml-cuda: equal, the plugin's own kernel
attention_kv ggml-cpu: equal
attention_kv ggml-cuda: equal, the plugin's own kernel
