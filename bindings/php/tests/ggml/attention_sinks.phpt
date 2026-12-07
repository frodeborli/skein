--TEST--
Attention sinks (gpt-oss: a logit per query head, a key of that score and a zero value in the softmax): attention()'s definition against a plain PHP computation, and attention_kv() with sinks (the cache, a window, slot pools) on ggml (flash attention with the sinks) against the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Attention, AttentionKv, Graph, Input, Project};

$run = fn($outs, $in, $backend, $opts = []) => array_map('nop_flat', (new Project(backend: $backend, options: $opts))->compute(new Graph($outs), $in));
function ints(array $v) { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]); }

// 1. the definition: softmax over the scores and the sink, the sink's weight dropped
mt_srand(3);
[$B, $H, $Hk, $T, $S, $D] = [1, 4, 2, 3, 6, 8];
$in = ['q' => nop_rand([$B, $H, $T, $D], 1.0), 'k' => nop_rand([$B, $Hk, $S, $D], 1.0), 'v' => nop_rand([$B, $Hk, $S, $D], 1.0), 'm' => (new Skein\Cast(nop_rand([$T, $S], 1.0), DType::Float32))->compute(), 'sk' => nop_rand([$H], 3.0)];
$m = new Skein\Less(new Input("m", DType::Float32, [$T, $S]), -5.0);   // a Bool mask: no key masked (no value below -5)
$a = new Attention(new Input('q', DType::Float32, [$B, $H, $T, $D]), new Input('k', DType::Float32, [$B, $Hk, $S, $D]), new Input('v', DType::Float32, [$B, $Hk, $S, $D]), $m, sinks: new Input('sk', DType::Float32, [$H]));
$got = $run(['o' => $a], $in, 'reference')[0];
[$qf, $kf, $vf, $sk] = [nop_flat($in['q']), nop_flat($in['k']), nop_flat($in['v']), nop_flat($in['sk'])];
$scale = 1 / sqrt($D); $worst = 0.0; $dropped = 0.0;
for ($h = 0; $h < $H; $h++) for ($t = 0; $t < $T; $t++) {
    $kh = intdiv($h, intdiv($H, $Hk)); $sc = [];
    for ($s = 0; $s < $S; $s++) { $dot = 0.0; for ($d = 0; $d < $D; $d++) $dot += $qf[($h * $T + $t) * $D + $d] * $kf[($kh * $S + $s) * $D + $d]; $sc[] = $dot * $scale; }
    $mx = max(max($sc), $sk[$h]); $e = array_map(fn($x) => exp($x - $mx), $sc); $z = array_sum($e) + exp($sk[$h] - $mx);
    $plain = array_sum($e);
    for ($d = 0; $d < $D; $d++) {
        $o = 0.0; for ($s = 0; $s < $S; $s++) $o += $e[$s] / $z * $vf[($kh * $S + $s) * $D + $d];
        $i = ($h * $T + $t) * $D + $d; $worst = max($worst, abs($o - $got[$i]));
        $dropped = max($dropped, abs($z - $plain));
    }
}
echo "attention: ", $worst < 1e-5 ? 'matches the definition' : "differs by $worst", ", the sink ", $dropped > 1e-3 ? 'takes weight' : 'takes none', "\n";

// 2. attention_kv: the caches, a window; and over slot pools; the reference against ggml's devices
$cases = [   // [H, Hk, D, MAX, positions, T, window, layout, slots?]
    [8, 2, 64, 40, [0], 5, 0, 'heads', false], [8, 2, 64, 40, [9], 1, 0, 'heads', false], [8, 2, 64, 40, [20], 1, 6, 'heads', false], [8, 2, 64, 40, [18], 4, 8, 'positions', false],
    [8, 2, 64, 40, [5, 30, 0], 1, 0, 'heads', true], [8, 2, 64, 40, [20, 3], 1, 8, 'positions', true], [8, 2, 64, 40, [4], 3, 0, 'heads', true],
];
foreach ($cases as $n => [$H, $Hk, $D, $MAX, $pos, $T, $win, $lay, $slots]) {
    mt_srand(10 + $n);
    $B = count($pos); $S = 4;
    $cs = $slots ? ($lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D]) : ($lay === 'heads' ? [$B, $Hk, $MAX, $D] : [$B, $MAX, $Hk, $D]);
    $dt = DType::Float16;
    $x = ['q' => nop_rand([$B, $T, $H * $D], 1.0), 'k' => nop_rand([$B, $T, $Hk * $D], 1.0), 'v' => nop_rand([$B, $T, $Hk * $D], 1.0), 'kp' => nop_rand($cs, 1.0, $dt), 'vp' => nop_rand($cs, 1.0, $dt), 'sk' => nop_rand([$H], 3.0)];
    $x['pos'] = $slots ? ints($pos) : ints([$pos[0]]);
    if ($slots) $x['sl'] = ints(array_slice([2, 0, 3], 0, $B));
    $in = fn($name) => new Input($name, $x[$name]->dtype, $x[$name]->shape->toArray());
    $mk = fn($sinks) => (new AttentionKv($in('q'), new Skein\Cast($in('k'), $dt), new Skein\Cast($in('v'), $dt), $in('kp'), $in('vp'), new Input('pos', DType::Int64, [$slots ? $B : 1]), $H, $Hk, null, $win, $lay, $slots ? new Input('sl', DType::Int64, [$B]) : null, 0.0, $sinks ? $in('sk') : null));
    $with = $mk(true); $without = $mk(false);
    $want = $run(['o' => $with], $x, 'reference')[0];
    $none = $run(['o' => $without], array_diff_key($x, ['sk' => 1]), 'reference')[0];
    $moved = 0.0; foreach ($want as $i => $w) $moved = max($moved, abs($w - $none[$i]));
    $line = "case $n" . ($slots ? ' slots' : '') . ": the sink " . ($moved > 1e-3 ? 'changes' : 'does not change') . " the output";
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $got = $run(['o' => $with], $x, 'ggml', ['device' => $d, 'require_kernels' => true])[0];
        $worst = 0.0; foreach ($got as $i => $g) $worst = max($worst, abs($g - $want[$i]));
        echo preg_replace('/:\d+$/', '', $d), " $line, ", $worst < 4e-3 ? 'ok' : "differs by $worst", "\n";
    }
}
?>
--EXPECTREGEX--
attention: matches the definition, the sink takes weight
(ggml-[a-z0-9]+ case \d( slots)?: the sink changes the output, ok\n?)+
