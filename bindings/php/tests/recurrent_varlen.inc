<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* (compiler 4, item 1+4) gated_delta_rule, causal_conv1d and ssm_scan over a flat token batch ($starts) against each sequence's own op over its state;
 * recurrent_varlen_check() prints one line per case, the reference's and then each target's (against the reference) */
require_once __DIR__ . '/slots.inc';
use Buffers\DType;
use Skein\{CausalConv1d, GatedDeltaRule, Graph, Input, Slice, SsmScan};

function recurrent_varlen_check(array $targets): void
{
    $in = fn(string $n, $x) => new Input($n, $x->dtype, $x->shape->toArray());
    $close = function (array $a, array $b, float $tol): bool { if (count($a) !== count($b)) return false; foreach ($a as $i => $x) if (abs($x - $b[$i]) > $tol * (1 + abs($b[$i]))) return false; return true; };
    $lens = [5, 1, 0, 3];
    $starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
    [$N, $S] = [end($starts), count($lens)];
    $tok = fn($t, int $s) => new Slice($t, [[0, 1], [$starts[$s], $starts[$s + 1]]]);
    $one = fn($t, int $s) => new Slice($t, [[$s, $s + 1]]);
    $st = Buffers\Buffer::fromString(pack('q*', ...$starts))->view(DType::Int64, [$S + 1]);
    $run = fn(string $be, array $opt, Graph $g, array $args) => array_map('slots_flat', (new Skein\Project(backend: $be, options: $opt))->compute($g, $args));
    // gated_delta_rule: 2 key heads, 4 value heads, dk 8, dv 6; g negative (a decay)
    [$Hk, $Hv, $dk, $dv] = [2, 4, 8, 6];
    $x = ['q' => slots_rand([1, $N, $Hk, $dk], DType::Float32, 11), 'k' => slots_rand([1, $N, $Hk, $dk], DType::Float32, 12), 'v' => slots_rand([1, $N, $Hv, $dv], DType::Float32, 13),
          'g' => (new Skein\Cast(slots_rand([1, $N, $Hv], DType::Float32, 14), DType::Float32) * 0.5 - 0.6)->compute(), 'b' => (new Skein\Cast(slots_rand([1, $N, $Hv], DType::Float32, 15), DType::Float32) * 0.4 + 0.5)->compute(),
          's' => slots_rand([$S, $Hv, $dk, $dv], DType::Float32, 16)];
    [$o, $s2] = array_values((new GatedDeltaRule($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('g', $x['g']), $in('b', $x['b']), $in('s', $x['s']), starts: new Input('st', DType::Int64, ['starts'])))->results);
    $g = new Graph(['o' => $o, 's' => $s2]);
    $args = $x + ['st' => $st];
    [$O, $SS] = $run('reference', [], $g, $args);
    $ok = true; $on = $Hv * $dv; $sn = $Hv * $dk * $dv;
    foreach ($lens as $s => $len) {
        if (!$len) { $ok = $ok && array_slice($SS, $s * $sn, $sn) === array_slice(slots_flat($x['s']), $s * $sn, $sn); continue; }
        [$o1, $s1] = array_values((new GatedDeltaRule($tok($x['q'], $s), $tok($x['k'], $s), $tok($x['v'], $s), $tok($x['g'], $s), $tok($x['b'], $s), $one($x['s'], $s)))->results);
        [$O1, $S1] = $run('reference', [], new Graph(['o' => $o1, 's' => $s1]), []);
        $ok = $ok && $close($O1, array_slice($O, $starts[$s] * $on, $len * $on), 1e-4) && $close($S1, array_slice($SS, $s * $sn, $sn), 1e-4);
    }
    echo "gated_delta_rule varlen reference: ", $ok ? 'each sequence its own gated_delta_rule, the empty one\'s state as it was' : 'WRONG', "\n";
    foreach ($targets as $label => [$be, $opt]) {
        [$O2, $S2] = $run($be, $opt, $g, $args);
        echo "gated_delta_rule varlen $label: ", $close($O2, $O, 1e-3) && $close($S2, $SS, 1e-3) ? 'within 1e-3' : 'OFF', "\n";
    }
    // ssm_scan (Mamba2): 4 heads in 2 groups, head dimension 3, state size 5; A negative
    [$H, $G, $P, $Ns] = [4, 2, 3, 5];
    $x = ['x' => slots_rand([1, $N, $H, $P], DType::Float32, 31), 'dt' => slots_rand([1, $N, $H], DType::Float32, 32), 'a' => (new Skein\Cast(slots_rand([$H], DType::Float32, 33), DType::Float32) * 0.5 - 1.0)->compute(),
          'b' => slots_rand([1, $N, $G, $Ns], DType::Float32, 34), 'c' => slots_rand([1, $N, $G, $Ns], DType::Float32, 35), 's' => slots_rand([$S, $H, $P, $Ns], DType::Float32, 36)];
    [$y, $s2] = array_values((new SsmScan($in('x', $x['x']), $in('dt', $x['dt']), $in('a', $x['a']), $in('b', $x['b']), $in('c', $x['c']), $in('s', $x['s']), new Input('st', DType::Int64, ['starts'])))->results);
    $g = new Graph(['y' => $y, 's' => $s2]);
    $args = $x + ['st' => $st];
    [$Y, $SS] = $run('reference', [], $g, $args);
    $ok = true; $yn = $H * $P; $sn = $H * $P * $Ns;
    foreach ($lens as $s => $len) {
        if (!$len) { $ok = $ok && array_slice($SS, $s * $sn, $sn) === array_slice(slots_flat($x['s']), $s * $sn, $sn); continue; }
        [$y1, $s1] = array_values((new SsmScan($tok($x['x'], $s), $tok($x['dt'], $s), $x['a'], $tok($x['b'], $s), $tok($x['c'], $s), $one($x['s'], $s)))->results);
        [$Y1, $S1] = $run('reference', [], new Graph(['y' => $y1, 's' => $s1]), []);
        $ok = $ok && $close($Y1, array_slice($Y, $starts[$s] * $yn, $len * $yn), 1e-4) && $close($S1, array_slice($SS, $s * $sn, $sn), 1e-4);
    }
    echo "ssm_scan varlen reference: ", $ok ? 'each sequence its own ssm_scan, the empty one\'s state as it was' : 'WRONG', "\n";
    foreach ($targets as $label => [$be, $opt]) {
        [$Y2, $S2] = $run($be, $opt, $g, $args);
        echo "ssm_scan varlen $label: ", $close($Y2, $Y, 1e-4) && $close($S2, $SS, 1e-4) ? 'within 1e-4' : 'OFF', "\n";
    }
    // causal_conv1d: 4 taps over 6 channels, with and without silu
    foreach ([false, true] as $silu) {
        [$C, $K] = [6, 4];
        $x = ['x' => slots_rand([1, $N, $C], DType::Float32, 21), 's' => slots_rand([$S, $C, $K - 1], DType::Float32, 22), 'w' => slots_rand([$C, $K], DType::Float32, 23)];
        [$y, $s2] = array_values((new CausalConv1d($in('x', $x['x']), $in('s', $x['s']), $in('w', $x['w']), $silu, new Input('st', DType::Int64, ['starts'])))->results);
        $g = new Graph(['y' => $y, 's' => $s2]);
        $args = $x + ['st' => $st];
        [$Y, $SS] = $run('reference', [], $g, $args);
        $ok = true; $sn = $C * ($K - 1);
        foreach ($lens as $s => $len) {
            if (!$len) { $ok = $ok && $close(array_slice($SS, $s * $sn, $sn), array_slice(slots_flat($x['s']), $s * $sn, $sn), 0); continue; }
            [$y1, $s1] = array_values((new CausalConv1d($tok($x['x'], $s), $one($x['s'], $s), $x['w'], $silu))->results);
            [$Y1, $S1] = $run('reference', [], new Graph(['y' => $y1, 's' => $s1]), []);
            $ok = $ok && $close($Y1, array_slice($Y, $starts[$s] * $C, $len * $C), 1e-6) && $close($S1, array_slice($SS, $s * $sn, $sn), 0);
        }
        $case = "causal_conv1d varlen" . ($silu ? ' silu' : '');
        echo "$case reference: ", $ok ? 'each sequence its own causal_conv1d, the empty one\'s state as it was' : 'WRONG', "\n";
        foreach ($targets as $label => [$be, $opt]) {
            [$Y2, $S2] = $run($be, $opt, $g, $args);
            echo "$case $label: ", $close($Y2, $Y, 1e-5) && $close($S2, $SS, 0) ? 'equal' : 'OFF', "\n";
        }
    }
}
