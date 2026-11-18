<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* slot pools: set_rows and attention_kv with slots on a backend against the reference backend (and attention_kv with slots against the one-sequence
 * attention_kv of each row); slots_check() prints one line per case */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{AttentionKv, Cast, Equal, Reshape, SetRows, Slice, Sum, Take, Where};

function slots_t(array $v, array $s, DType $dt) { $t = Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $s); return $dt === DType::Float32 ? $t : (new Cast($t, $dt))->compute(); }
function slots_i(array $v) { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]); }
function slots_flat($t): array { return iterator_to_array(new RecursiveIteratorIterator(new RecursiveArrayIterator((new Cast($t->to(Buffers\CpuDevice::get()), DType::Float32))->compute()->jsonSerialize())), false); }
function slots_close(float $a, float $b): bool { return is_nan($a) || is_nan($b) ? is_nan($a) && is_nan($b) : (is_infinite($a) || is_infinite($b) ? $a === $b : abs($a - $b) <= 1e-5 * (1 + abs($b))); }
function slots_rand(array $s, DType $dt, int $seed): Buffers\Tensor { mt_srand($seed); return slots_t(array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, array_product($s))), $s, $dt); }

/** @param array<string, array{string, array}> $targets label => [backend, options] */
function slots_check(array $targets): void
{
    $in = fn(string $n, $x) => new Input($n, $x->dtype, $x->shape->toArray());
    foreach ([DType::Float32, DType::Float16] as $dt) {
        // set_rows: two rows of a pool of four, the others untouched
        $pool = slots_rand([4, 3, 5], $dt, 1); $rows = slots_rand([2, 3, 5], $dt, 2);
        $g = new Graph(['y' => new SetRows($in('p', $pool), new Input('i', DType::Int64, ['batch']), $in('r', $rows))]);
        $args = ['p' => $pool, 'i' => slots_i([3, 1]), 'r' => $rows];
        $want = slots_flat((new Skein\Project(backend: 'reference'))->compute($g, $args)[0]);
        $p = slots_flat($pool); $r = slots_flat($rows);
        $exact = array_merge(array_slice($p, 0, 15), array_slice($r, 15, 15), array_slice($p, 30, 15), array_slice($r, 0, 15));
        echo "set_rows {$dt->name} reference: ", $want === $exact ? 'rows 3, 1 replaced' : 'WRONG', "\n";
        foreach ($targets as $label => [$be, $opt]) echo "set_rows {$dt->name} $label: ", slots_flat((new Skein\Project(backend: $be, options: $opt))->compute($g, $args)[0]) === $want ? 'equal' : 'DIFFERENT', "\n";
        // a recurrent state of a pool (Qwen3_5::stateOf()): take(pool, slots), the rows at position 0 reset to a fill value, the new state written back with set_rows.
        // B = 1, 3 (one view; one gather); fills 0 and 1.5 (the ggml plugin fills those rows in place before the run); an infinity and a NaN in the reset rows' old states
        foreach ([[[2], [0]], [[2, 0, 3], [0, 5, 0]], [[1, 3, 0], [7, 0, 2]]] as [$sl, $ps]) foreach ([0.0, 1.5] as $fill) {
            $B = count($sl);
            $pv = slots_flat(slots_rand([4, 3, 8], DType::Float32, 8));
            $pv[2 * 24 + 5] = INF; $pv[2 * 24 + 6] = NAN; $pv[0] = -INF;
            $pool = slots_t($pv, [4, 3, 8], $dt);
            $pin = $in('p', $pool); $sin = new Input('sl', DType::Int64, ['batch']); $posin = new Input('pos', DType::Int64, ['batch']);
            $state = new Where(new Reshape(new Equal($posin, 0), [$sin->shape[0], 1, 1]), $fill, new Take($pin, $sin, 0));
            $new = new Cast(new Cast($state, DType::Float32) * 0.5 + 0.25, $dt);
            $g = new Graph(['y' => new Sum(new Cast($state, DType::Float32), -1), 'p' => new SetRows($pin, $sin, $new)]);
            $args = ['p' => $pool, 'sl' => slots_i($sl), 'pos' => slots_i($ps)];
            [$Y, $P] = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args));
            $okr = true;   // the reference as defined: each row from its slot, or the fill; the pool's other rows untouched
            foreach ($sl as $b => $s) {
                $row = $ps[$b] === 0 ? array_fill(0, 24, $fill) : array_slice(slots_flat($pool), $s * 24, 24);
                for ($r = 0; $r < 3; $r++) $okr = $okr && slots_close($Y[$b * 3 + $r], array_sum(array_slice($row, $r * 8, 8)));
            }
            foreach (range(0, 3) as $s) if (!in_array($s, $sl, true)) $okr = $okr && json_encode(array_slice($P, $s * 24, 24)) === json_encode(array_slice(slots_flat($pool), $s * 24, 24));
            $case = "pool state reset {$dt->name} B=$B fill=$fill";
            echo "$case reference: ", $okr ? 'rows reset or taken, other slots untouched' : 'WRONG', "\n";
            foreach ($targets as $label => [$be, $opt]) {
                [$Y2, $P2] = array_map('slots_flat', (new Skein\Project(backend: $be, options: $opt))->compute($g, ['p' => slots_t($pv, [4, 3, 8], $dt)] + $args));
                $same = json_encode($P2) === json_encode($P);
                $close = count($Y2) === count($Y);
                foreach ($Y2 as $i => $y) $close = $close && slots_close($y, $Y[$i]);
                echo "$case $label: ", $same ? 'pool equal' : 'pool DIFFERENT', ', rows ', $close ? 'equal' : 'OFF ' . json_encode(array_map(fn($x) => is_nan($x) ? 'nan' : $x, $Y2)), "\n";
            }
        }
        // attention_kv with slots: B = 2 rows at slots 2 and 0 of 3, positions 4 and 1; T = 1 and 3; heads and positions layouts; a window
        foreach ([1, 3] as $T) foreach (['heads', 'positions'] as $lay) foreach ([0, 3] as $win) {
            [$H, $Hk, $D, $S, $MAX] = [4, 2, 64, 3, 9];
            $cs = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
            $x = ['q' => slots_rand([2, $T, $H * $D], $dt, 3), 'k' => slots_rand([2, $T, $Hk * $D], $dt, 4), 'v' => slots_rand([2, $T, $Hk * $D], $dt, 5), 'kp' => slots_rand($cs, $dt, 6), 'vp' => slots_rand($cs, $dt, 7)];
            $args = $x + ['pos' => slots_i([4, 1]), 'sl' => slots_i([2, 0])];
            [$o, $k2, $v2] = array_values((new AttentionKv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('kp', $x['kp']), $in('vp', $x['vp']), new Input('pos', DType::Int64, ['batch']), $H, $Hk, null, $win, $lay, new Input('sl', DType::Int64, ['batch'])))->results);
            $g = new Graph(['o' => $o, 'k' => $k2, 'v' => $v2]);
            [$O, $K, $V] = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args));
            // per row: the one-sequence attention_kv over the row's slot
            $ok = true; $n = $T * $H * $D; $cn = $MAX * $Hk * $D;
            foreach ([[0, 2, 4], [1, 0, 1]] as [$b, $s, $p]) {
                $one = fn($t) => new Slice($t, [[$b, $b + 1]]);
                $slot = fn($t) => new Slice($t, [[$s, $s + 1]]);
                [$o1, $k1] = array_values((new AttentionKv($one($x['q']), $one($x['k']), $one($x['v']), $slot($x['kp']), $slot($x['vp']), slots_i([$p]), $H, $Hk, null, $win, $lay))->results);
                [$O1, $K1] = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute((new Graph(['o' => $o1, 'k' => $k1])), []));
                $ok = $ok && $O1 === array_slice($O, $b * $n, $n) && $K1 === array_slice($K, $s * $cn, $cn);
            }
            $ok = $ok && array_slice($K, $cn, $cn) === array_slice(slots_flat($x['kp']), $cn, $cn);   // slot 1: untouched
            $case = "attention_kv slots {$dt->name} T=$T $lay window=$win";
            echo "$case reference: ", $ok ? 'each row its own attention_kv, slot 1 untouched' : 'WRONG', "\n";
            foreach ($targets as $label => [$be, $opt]) {
                [$O2, $K2, $V2] = array_map('slots_flat', (new Skein\Project(backend: $be, options: $opt))->compute($g, $args));
                $err = 0.0;
                foreach ($O2 as $i => $y) $err = max($err, abs($y - $O[$i]) / (1 + abs($O[$i])));
                echo "$case $label: ", $K2 === $K && $V2 === $V ? 'caches equal' : 'caches DIFFERENT', ', output ', $err <= 1e-3 ? 'within 1e-3' : sprintf('OFF by %.2e', $err), "\n";
            }
        }
    }
}
