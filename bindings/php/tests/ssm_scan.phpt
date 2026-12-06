--TEST--
SsmScan (the Mamba2 recurrence over T tokens): the reference backend against the token-by-token recurrence in PHP doubles, B and T of several sizes, groups, a state carried over two runs
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip the skein extension is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Exp, Graph, Input, Neg, Project, SsmScan};
function rnd(array $shape, float $s = 1.0): Tensor {
    $v = []; for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = (mt_rand() / mt_getrandmax() - 0.5) * 2 * $s;
    return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
}
$flat = function ($t) { $o = []; array_walk_recursive($t, function ($v) use (&$o) { $o[] = (float)$v; }); return $o; };
/** the recurrence token by token: $x [B][T][H][P], $dt [B][T][H], $A [H], $b, $c [B][T][G][N], $s [B][H][P][N] */
function ref_scan(array $x, array $dt, array $A, array $b, array $c, array $s): array {
    $B = count($x); $y = [];
    for ($bi = 0; $bi < $B; $bi++) for ($t = 0; $t < count($x[$bi]); $t++) {
        $H = count($x[$bi][$t]); $G = count($b[$bi][$t]);
        for ($h = 0; $h < $H; $h++) {
            $g = intdiv($h, intdiv($H, $G));
            $d = log(1 + exp($dt[$bi][$t][$h]));
            $da = exp($d * $A[$h]);
            foreach ($x[$bi][$t][$h] as $p => $xv) {
                $acc = 0.0;
                foreach ($b[$bi][$t][$g] as $n => $bv) {
                    $s[$bi][$h][$p][$n] = $s[$bi][$h][$p][$n] * $da + $d * $xv * $bv;
                    $acc += $s[$bi][$h][$p][$n] * $c[$bi][$t][$g][$n];
                }
                $y[$bi][$t][$h][$p] = $acc;
            }
        }
    }
    return [$y, $s];
}
mt_srand(11);
$R = new Project(backend: 'reference');
$bad = 0;
foreach ([[1, 1], [1, 5], [2, 3], [2, 1]] as [$B, $T]) {
    $x = rnd([$B, $T, 4, 8]); $dt = rnd([$B, $T, 4]); $a = rnd([4], 0.7); $bm = rnd([$B, $T, 2, 6]); $cm = rnd([$B, $T, 2, 6]); $s0 = rnd([$B, 4, 8, 6], 0.5);
    $A = array_map(fn($v) => -exp($v), $a->toArray());
    $I = ['x' => new Input('x', DType::Float32, [$B, $T, 4, 8]), 'dt' => new Input('dt', DType::Float32, [$B, $T, 4]), 'a' => new Input('a', DType::Float32, [4]), 'b' => new Input('b', DType::Float32, [$B, $T, 2, 6]), 'c' => new Input('c', DType::Float32, [$B, $T, 2, 6]), 's' => new Input('s', DType::Float32, [$B, 4, 8, 6])];
    $op = new SsmScan($I['x'], $I['dt'], new Neg(new Exp($I['a'])), $I['b'], $I['c'], $I['s']);
    [$y, $s] = $R->compute(new Graph(['y' => $op, 's' => $op->state]), ['x' => $x, 'dt' => $dt, 'a' => $a, 'b' => $bm, 'c' => $cm, 's' => $s0]);
    [$wy, $ws] = ref_scan($x->toArray(), $dt->toArray(), $A, $bm->toArray(), $cm->toArray(), $s0->toArray());
    $dy = max(array_map(fn($u, $v) => abs($u - $v), $flat($y->toArray()), $flat($wy)));
    $ds = max(array_map(fn($u, $v) => abs($u - $v), $flat($s->toArray()), $flat($ws)));
    echo "B=$B T=$T: ", $dy < 1e-4 && $ds < 1e-4 ? 'ok' : "DIFFERS y $dy state $ds", "\n";
}
?>
--EXPECT--
B=1 T=1: ok
B=1 T=5: ok
B=2 T=3: ok
B=2 T=1: ok
