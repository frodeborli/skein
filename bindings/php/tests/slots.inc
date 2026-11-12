<?php
/* slot pools: set_rows and attention_kv with slots on a backend against the reference backend (and attention_kv with slots against the one-sequence
 * attention_kv of each row); slots_check() prints one line per case */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};

function slots_t(array $v, array $s, DType $dt) { $t = Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $s); return $dt === DType::Float32 ? $t : Skein\cast($t, $dt)->compute(); }
function slots_i(array $v) { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]); }
function slots_flat($t): array { return iterator_to_array(new RecursiveIteratorIterator(new RecursiveArrayIterator(Skein\cast($t->to(Buffers\CpuDevice::get()), DType::Float32)->compute()->jsonSerialize())), false); }
function slots_rand(array $s, DType $dt, int $seed): Buffers\Tensor { mt_srand($seed); return slots_t(array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, array_product($s))), $s, $dt); }

/** @param array<string, array{string, array}> $targets label => [backend, options] */
function slots_check(array $targets): void
{
    $in = fn(string $n, $x) => new Input($n, $x->dtype, $x->shape->toArray());
    foreach ([DType::Float32, DType::Float16] as $dt) {
        // set_rows: two rows of a pool of four, the others untouched
        $pool = slots_rand([4, 3, 5], $dt, 1); $rows = slots_rand([2, 3, 5], $dt, 2);
        $g = new Graph(['y' => Skein\set_rows($in('p', $pool), new Input('i', DType::Int64, ['batch']), $in('r', $rows))]);
        $args = ['p' => $pool, 'i' => slots_i([3, 1]), 'r' => $rows];
        $want = slots_flat($g->withBackend('reference')->compute($args)[0]);
        $p = slots_flat($pool); $r = slots_flat($rows);
        $exact = array_merge(array_slice($p, 0, 15), array_slice($r, 15, 15), array_slice($p, 30, 15), array_slice($r, 0, 15));
        echo "set_rows {$dt->name} reference: ", $want === $exact ? 'rows 3, 1 replaced' : 'WRONG', "\n";
        foreach ($targets as $label => [$be, $opt]) echo "set_rows {$dt->name} $label: ", slots_flat($g->withBackend($be, $opt)->compute($args)[0]) === $want ? 'equal' : 'DIFFERENT', "\n";
        // attention_kv with slots: B = 2 rows at slots 2 and 0 of 3, positions 4 and 1; T = 1 and 3; heads and positions layouts; a window
        foreach ([1, 3] as $T) foreach (['heads', 'positions'] as $lay) foreach ([0, 3] as $win) {
            [$H, $Hk, $D, $S, $MAX] = [4, 2, 64, 3, 9];
            $cs = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
            $x = ['q' => slots_rand([2, $T, $H * $D], $dt, 3), 'k' => slots_rand([2, $T, $Hk * $D], $dt, 4), 'v' => slots_rand([2, $T, $Hk * $D], $dt, 5), 'kp' => slots_rand($cs, $dt, 6), 'vp' => slots_rand($cs, $dt, 7)];
            $args = $x + ['pos' => slots_i([4, 1]), 'sl' => slots_i([2, 0])];
            [$o, $k2, $v2] = Skein\attention_kv($in('q', $x['q']), $in('k', $x['k']), $in('v', $x['v']), $in('kp', $x['kp']), $in('vp', $x['vp']), new Input('pos', DType::Int64, ['batch']), $H, $Hk, null, $win, $lay, new Input('sl', DType::Int64, ['batch']));
            $g = new Graph(['o' => $o, 'k' => $k2, 'v' => $v2]);
            [$O, $K, $V] = array_map('slots_flat', $g->withBackend('reference')->compute($args));
            // per row: the one-sequence attention_kv over the row's slot
            $ok = true; $n = $T * $H * $D; $cn = $MAX * $Hk * $D;
            foreach ([[0, 2, 4], [1, 0, 1]] as [$b, $s, $p]) {
                $one = fn($t) => Skein\slice($t, [[$b, $b + 1]]);
                $slot = fn($t) => Skein\slice($t, [[$s, $s + 1]]);
                [$o1, $k1] = Skein\attention_kv($one($x['q']), $one($x['k']), $one($x['v']), $slot($x['kp']), $slot($x['vp']), slots_i([$p]), $H, $Hk, null, $win, $lay);
                [$O1, $K1] = array_map('slots_flat', (new Graph(['o' => $o1, 'k' => $k1]))->withBackend('reference')->compute([]));
                $ok = $ok && $O1 === array_slice($O, $b * $n, $n) && $K1 === array_slice($K, $s * $cn, $cn);
            }
            $ok = $ok && array_slice($K, $cn, $cn) === array_slice(slots_flat($x['kp']), $cn, $cn);   // slot 1: untouched
            $case = "attention_kv slots {$dt->name} T=$T $lay window=$win";
            echo "$case reference: ", $ok ? 'each row its own attention_kv, slot 1 untouched' : 'WRONG', "\n";
            foreach ($targets as $label => [$be, $opt]) {
                [$O2, $K2, $V2] = array_map('slots_flat', $g->withBackend($be, $opt)->compute($args));
                $err = 0.0;
                foreach ($O2 as $i => $y) $err = max($err, abs($y - $O[$i]) / (1 + abs($O[$i])));
                echo "$case $label: ", $K2 === $K && $V2 === $V ? 'caches equal' : 'caches DIFFERENT', ', output ', $err <= 1e-3 ? 'within 1e-3' : sprintf('OFF by %.2e', $err), "\n";
            }
        }
    }
}
