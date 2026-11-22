--TEST--
ggml-cuda, round 91: the plugin's own 4-bit AWQ product (awq.cu, qmv_awq.cuh: the weight's own 4-bit values in a repacked device copy, q - z exact, each group's sum in Float32 times s) gives the reference backend's bits on exact inputs (integer activations, power-of-two scales: every product and sum exact) at every row count from 1 to 20, by the mat-vec (awq_mv_rows=4: up to 4 rows) and by the tensor cores (awq_mv_rows=0), deterministic or not; N odd (61), K with a part chunk (448 = 3 chunks of 128 and two groups), with zero points and without; random inputs within Float32 accumulation of the exact weights; at matmul precision 'highest' up to 4 rows.
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip needs ggml-cuda'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMulNbits, Cast};

$N = 61; $K = 448; $nb = $K / 32;
mt_srand(11);
$host = fn($t) => $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
$qb = ''; for ($i = 0; $i < intdiv($N * $K + 1, 2); $i++) $qb .= chr(mt_rand(0, 255));
$zu4 = ''; for ($i = 0; $i < intdiv($N * $nb + 1, 2); $i++) $zu4 .= chr(mt_rand(0, 255));
$Bq = Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]);
$Z = Buffer::fromString($zu4)->view(DType::UInt4, [$N, $nb]);
$scales = function (bool $exact) use ($N, $nb) {
    $v = []; for ($i = 0; $i < $N * $nb; $i++) $v[] = $exact ? 2.0 ** -mt_rand(3, 6) : mt_rand(100, 999) / 99991.0;
    return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$N, $nb])->convert(DType::Float16);
};
$x = new Input('x', DType::Float16, ['t', $K]);
$ref = new Project(backend: 'reference');
$bad = [];
foreach ([true, false] as $exact) {
    $s = $scales($exact);
    foreach (['zero points' => $Z, 'no zero points' => null] as $zn => $zz) {
        $g = new Graph(['y' => $zz ? new MatMulNbits($x, $Bq, $s, $zz, $N, $K, 32) : new MatMulNbits($x, $Bq, $s, null, $N, $K, 32)]);
        $cfgs = [];
        foreach (['0', '4'] as $mv) foreach ([false, true] as $det) $cfgs["awq_mv_rows=$mv" . ($det ? ', deterministic' : '')] = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_mv_rows' => $mv], numerics: 'exact', deterministic: $det);
        foreach (range(1, 20) as $T) {
            $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = $exact ? mt_rand(-3, 3) : mt_rand(-4000, 4000) / 1000.0;
            $xt = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16);
            $want = $host($ref->compute($g, ['x' => $xt])[0]);
            $wv = $want->convert(DType::Float32)->toArray();
            foreach ($cfgs as $cn => $p) {
                $got = $host($p->compute($g, ['x' => $xt])[0]);
                if ($exact) { if ($got->buffer->toString() !== $want->buffer->toString()) $bad[] = "exact, $zn, $cn, T=$T: other bits"; continue; }
                $gv = $got->convert(DType::Float32)->toArray();
                foreach ($wv as $r => $row) foreach ($row as $n => $w) if (abs($gv[$r][$n] - $w) > 2e-3 * max(1.0, abs($w))) { $bad[] = "random, $zn, $cn, T=$T, [$r][$n]: $gv[$r][$n] against $w"; break 2; }
            }
        }
    }
}
echo $bad ? implode("\n", array_slice($bad, 0, 10)) . "\n" : "every row count, both kernels, deterministic or not: the reference's bits on exact inputs, within rounding on random ones\n";
// at matmul precision 'highest' (prefer 'accuracy'): the own product up to 4 rows (the mat-vec: the Float32 activation as it is), the same bits
$s = $scales(true);
$g = new Graph(['y' => new MatMulNbits($x, $Bq, $s, $Z, $N, $K, 32)]);
$pa = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], numerics: 'exact', prefer: 'accuracy');
$ok = true;
foreach ([1, 3, 4] as $T) {
    $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = mt_rand(-3, 3);
    $xt = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16);
    if ($host($pa->compute($g, ['x' => $xt])[0])->buffer->toString() !== $host($ref->compute($g, ['x' => $xt])[0])->buffer->toString()) $ok = false;
}
echo $ok ? "highest: the reference's bits at 1, 3 and 4 rows\n" : "highest: other bits\n";
$own = fn(Project $p, Graph $g) => array_sum(array_map(fn($pl) => $pl['backend_info']['own_nodes'] ?? 0, $p->stats($g)['plans']));
echo $own($pa, $g) >= 1 ? "highest: the plugin's own node\n" : "highest: no own node\n";
$pt = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_mv_rows' => '0'], numerics: 'exact');
$pt->compute($g, ['x' => Buffer::fromString(str_repeat("\0", 8 * $K * 2))->view(DType::Float16, [8, $K])]);
echo $own($pt, $g) >= 1 ? "8 rows: the plugin's own node\n" : "8 rows: no own node\n";
$po = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_kernel' => 'off'], numerics: 'exact');
$po->compute($g, ['x' => Buffer::fromString(str_repeat("\0", 8 * $K * 2))->view(DType::Float16, [8, $K])]);
echo $own($po, $g) === 0 ? "awq_kernel=off: no own node\n" : "awq_kernel=off: an own node\n";
// numerics 'mixed', many rows (prefill): from awq_mmq_from rows ggml's MMQ of an exact Q5_0 copy, the activation rounded to Q8_1 by it; fewer by the
// plugin's kernels in passes of 16. Both within Q8_1's rounding of the reference
$s = $scales(false);
$xq = new Cast(new Cast(new Cast($x, DType::Float32), 'q8_1'), DType::Float16);   // (the activation quantisation of a model under 'mixed', CausalLM::q8())
$g = new Graph(['y' => new MatMulNbits($xq, $Bq, $s, $Z, $N, $K, 32)]);
$bad = []; $res = []; $in = [];
foreach ([64, 77, 130] as $T) { $xs = []; for ($i = 0; $i < $T * $K; $i++) $xs[] = mt_rand(-4000, 4000) / 1000.0; $in[$T] = Buffer::fromString(pack('g*', ...$xs))->view(DType::Float32, [$T, $K])->convert(DType::Float16); }
foreach (['64' => 'MMQ', '0' => 'passes of 16'] as $from => $what) {
    $pm = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'awq_mmq_from' => $from], numerics: 'mixed');
    foreach ($in as $T => $xt) {
        $wv = $host($ref->compute($g, ['x' => $xt])[0])->convert(DType::Float32)->toArray();
        $gv = $host($pm->compute($g, ['x' => $xt])[0])->convert(DType::Float32)->toArray();
        $m = 0.0; $e = 0.0;
        foreach ($wv as $r => $row) foreach ($row as $n => $w) { $m = max($m, abs($w)); $e = max($e, abs($gv[$r][$n] - $w)); }
        if ($e > 1e-2 * $m) $bad[] = "$what, T=$T: off by $e of $m";
        $res[$from][$T] = $gv;
    }
}
if ($res['64'][64] === $res['0'][64]) $bad[] = 'MMQ gave the bits of the passes of 16 (not taken?)';
echo $bad ? implode("\n", $bad) . "\n" : "mixed, 64 to 130 rows, by MMQ and in passes of 16: within Q8_1's rounding\n";
?>
--EXPECT--
every row count, both kernels, deterministic or not: the reference's bits on exact inputs, within rounding on random ones
highest: the reference's bits at 1, 3 and 4 rows
highest: the plugin's own node
8 rows: the plugin's own node
awq_kernel=off: no own node
mixed, 64 to 130 rows, by MMQ and in passes of 16: within Q8_1's rounding
