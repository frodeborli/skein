--TEST--
ggml: argmax as skein-std writes it over one and two rows of 248320 (the 27B's vocabulary), split over many blocks on ggml-cuda (round 96: one block a row took 99.5 us): ties across the parts resolve to the lowest index, a largest in the last place, NaN rows give the first NaN, a row of -inf or of NaN its first, as on one block
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, Cast, Equal, Max, Neg, Reshape, Where};

// skein-std's Argmax: the first largest, and for a row with a NaN the first NaN (isnan as LogicalNot(x == x))
function first($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
function am($x, int $n) { $r = first($x, $n); return new Where(new Equal($r, $n), first(new Cast(new Equal(new Cast(new Equal($x, $x), DType::Bool), false), DType::Float32), $n), $r); }
$n = 248320;
mt_srand(7);
$rnd = function () use ($n) { $v = []; for ($k = 0; $k < $n; $k++) $v[] = mt_rand() / mt_getrandmax(); return $v; };
$rows = [];
$v = $rnd(); $v[200001] = 4.0; $v[123457] = 4.0; $v[9] = 4.0; $rows[] = [$v, 9];                 // three equal largest, in different parts: the first
$v = $rnd(); $v[$n - 1] = 2.0; $rows[] = [$v, $n - 1];                                          // the last place
$v = array_fill(0, $n, -3.25); $rows[] = [$v, 0];                                                // all equal
$v = $rnd(); $v[150000] = 9.0; $v[170001] = NAN; $v[160000] = NAN; $rows[] = [$v, 160000];       // NaNs: the first NaN
$v = $rnd(); $v[$n - 2] = 5.0; $v[$n - 3] = 5.0; $rows[] = [$v, $n - 3];                          // a tie at the end of the last part
$rows[] = [array_fill(0, $n, -INF), 0];                                                        // all -inf: the first (was 2^31 - 1: no part took a value)
$rows[] = [array_fill(0, $n, NAN), 0];                                                         // all NaN: the first NaN
$g1 = new Graph(['i' => am(new Input('x', DType::Float32, [1, $n]), $n)]);
$g2 = new Graph(['i' => am(new Input('x', DType::Float32, [2, $n]), $n)]);
foreach (Skein\backends()['ggml'] as $d) {
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $bad = [];
    foreach ($rows as $k => [$row, $want]) {
        $got = $p->compute($g1, ['x' => Buffer::fromString(pack('g*', ...$row))->view(DType::Float32, [1, $n])])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
        if ($got !== [$want]) $bad[] = "row $k: " . json_encode($got) . " (want $want)";
    }
    $got = $p->compute($g2, ['x' => Buffer::fromString(pack('g*', ...$rows[0][0], ...$rows[3][0]))->view(DType::Float32, [2, $n])])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    if ($got !== [9, 160000]) $bad[] = 'two rows: ' . json_encode($got);
    $ok[] = $bad ? "$d: " . implode(', ', $bad) : null;
}
echo implode("\n", array_filter($ok)) ?: 'every device: the first largest, the first NaN', "\n";
?>
--EXPECT--
every device: the first largest, the first NaN
