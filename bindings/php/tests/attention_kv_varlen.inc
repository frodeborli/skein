<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (compiler 4, item 1+4) attention_kv over a flat token batch (varlen: $starts) against each sequence's one-sequence attention_kv over its slot;
 * varlen_check() prints one line per case, the reference's and then each target's (against the reference) */
require_once __DIR__ . '/slots.inc';
use Buffers\DType;
use Skein\{AttentionKv, Graph, Input, Slice};

/** @param array<string, array{string, array}> $targets label => [backend, options] */
function varlen_check(array $targets, array $dtypes = [DType::Float32], int $D = 16, int $MAX = 12): void
{
    $in = fn(string $n, $x) => new Input($n, $x->dtype, $x->shape->toArray());
    // four sequences, one of no tokens: lengths 5, 1, 0, 3 from positions 0, 7, 3, 2 (with a cache of 40: 20, 1, 0, 3 from 18, 7, 3, 2) in slots 2, 0, 3, 1 of 5 (slot 4 and the empty one's slot 3 untouched)
    [$lens, $poss, $sls] = [[5, 1, 0, 3], [0, 7, 3, 2], [2, 0, 3, 1]];
    if ($MAX >= 40) [$lens, $poss] = [[20, 1, 0, 3], [18, 7, 3, 2]];   // (a sequence of two blocks of 16, the second past the cache's end: it starts earlier)
    $starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
    $N = end($starts);
    foreach ($dtypes as $dt) foreach (['heads', 'positions'] as $lay) foreach ([0, 3] as $win) {
        [$H, $Hk, $S] = [4, 2, 5];
        $cs = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
        $x = ['q' => slots_rand([1, $N, $H * $D], $dt, 3), 'k' => slots_rand([1, $N, $Hk * $D], $dt, 4), 'v' => slots_rand([1, $N, $Hk * $D], $dt, 5), 'kp' => slots_rand($cs, $dt, 6), 'vp' => slots_rand($cs, $dt, 7)];
        $args = $x + ['pos' => slots_i($poss), 'sl' => slots_i($sls), 'st' => slots_i($starts)];
        [$o, $k2, $v2] = array_values((new AttentionKv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('kp', $x['kp']), $in('vp', $x['vp']), new Input('pos', DType::Int64, ['seqs']), $H, $Hk, null, $win, $lay,
            new Input('sl', DType::Int64, ['seqs']), starts: new Input('st', DType::Int64, ['starts'])))->results);
        $g = new Graph(['o' => $o, 'k' => $k2, 'v' => $v2]);
        [$O, $K, $V] = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args));
        $ok = count($O) === $N * $H * $D; $cn = $MAX * $Hk * $D;
        foreach ($lens as $s => $len) {
            if (!$len) continue;
            $tok = fn($t) => new Slice($t, [[0, 1], [$starts[$s], $starts[$s] + $len]]);
            $slot = fn($t) => new Slice($t, [[$sls[$s], $sls[$s] + 1]]);
            [$o1, $k1, $v1] = array_values((new AttentionKv($tok($x['q']), $tok($x['k']), $tok($x['v']), $slot($x['kp']), $slot($x['vp']), slots_i([$poss[$s]]), $H, $Hk, null, $win, $lay))->results);
            [$O1, $K1, $V1] = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute(new Graph(['o' => $o1, 'k' => $k1, 'v' => $v1]), []));
            $n = $H * $D;
            $close = count($O1) === $len * $n;
            foreach ($O1 as $i => $y) $close = $close && slots_close($y, $O[$starts[$s] * $n + $i]);
            $ok = $ok && $close && $K1 === array_slice($K, $sls[$s] * $cn, $cn) && $V1 === array_slice($V, $sls[$s] * $cn, $cn);
        }
        foreach ([3, 4] as $s) $ok = $ok && array_slice($K, $s * $cn, $cn) === array_slice(slots_flat($x['kp']), $s * $cn, $cn);   // the empty sequence's slot and the unused one
        $case = "attention_kv varlen {$dt->name} D=$D $lay window=$win";
        echo "$case reference: ", $ok ? 'each sequence its own attention_kv, slots 3 and 4 untouched' : 'WRONG', "\n";
        foreach ($targets as $label => [$be, $opt]) {
            [$O2, $K2, $V2] = array_map('slots_flat', (new Skein\Project(backend: $be, options: $opt))->compute($g, $args));
            $err = 0.0;
            foreach ($O2 as $i => $y) $err = max($err, abs($y - $O[$i]) / (1 + abs($O[$i])));
            echo "$case $label: ", $K2 === $K && $V2 === $V ? 'caches equal' : 'caches DIFFERENT', ', output ', count($O2) === count($O) && $err <= 1e-3 ? 'within 1e-3' : sprintf('OFF by %.2e', $err), "\n";
        }
    }
}
