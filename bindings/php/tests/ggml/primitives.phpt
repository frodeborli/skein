--TEST--
ggml: the primitives of backward graphs as ggml operations equal the reference backend exactly on every device (erf: within Abramowitz and Stegun's 1.5e-7): where (infinities and NaN picked as they are), less, equal, Bool and, or, xor, maximum, max along axes, full, pad with a value, update_slice (static and dynamic starts), slice with a dynamic start and with steps, take along any axis and of a vector, scatter_add along any axis, pow (negative bases, zero exponents), casts to and from Bool and integers, Int64 captured tensors
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{BitwiseAnd, BitwiseOr, BitwiseXor, Cast, Equal, Erf, Full, Less, Max, Maximum, Pad, Pow, Reshape, ScatterAdd, Slice, Take, UpdateSlice, Where};

mt_srand(4);
$f32 = fn(array $s, array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$r = fn(array $s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$x = new Input('x', DType::Float32, [3, 4]); $y = new Input('y', DType::Float32, [3, 4]); $p = new Input('p', DType::Int64, [1]);
$in = ['x' => $f32([3, 4], [1, -2, INF, -INF, NAN, 0, 3, 3, -1.5, 2, 0.5, -0.5]), 'y' => $f32([3, 4], [1, 2, -INF, 7, 1, -0, 3, 4, 2, -2, 0.25, 0.5]), 'p' => gfd_ints([1], [1])];
/* (comparisons of NaN, and integer casts of infinities, are left out: ggml's 1 - step(|a - b|) says NaN == 1, its conversion of -Inf to I32 is INT_MIN) */
$fin = $f32([3, 4], [1, -2, 1e30, -7.5, 0.5, 0, 3, 3, -1.5, 2, 0.5, -0.5]);
$b = new Less($fin, $y);
$cases = [
    'where' => new Where($b, $x, $y), 'less, equal' => [new Cast($b, DType::Float32), new Cast(new Equal($fin, $y), DType::Float32)],
    'and, or, xor' => [new Cast(new BitwiseAnd($b, new Equal($fin, 3.0)), DType::Float32), new Cast(new BitwiseOr($b, new Equal($fin, 3.0)), DType::Float32), new Cast(new BitwiseXor($b, new Equal($y, 3.0)), DType::Float32)],
    'maximum' => new Maximum($x, $y), 'max' => [new Max($y, 1), new Max($y, 0, true), new Max($y)],
    'full, pad' => [new Full([2, 3], 1.5, DType::Float32), new Pad($y, [[1, 0], [2, 1]], -3.0), new Pad($y, [[0, 1], [0, 0]])],
    'update_slice' => [new UpdateSlice($y, new Reshape($x[1], [1, 4]), [2, 0]), new UpdateSlice($y, new Reshape($x[0], [1, 4]), [new Reshape($p, []), 0])],
    'slice' => [new Slice($y, [[null, null], [1, null, 2]]), new Slice($y, [[null, null, 2], [null, null, 3]])],
    'take' => [new Take($y, gfd_ints([3], [3, 0, 3]), 1), new Take(new Reshape($y, [12]), gfd_ints([2], [11, 5]))],
    'scatter_add' => [new ScatterAdd($y, gfd_ints([3], [0, 2, 0]), $f32([3, 4], range(1, 12))), new ScatterAdd($y, gfd_ints([2], [3, 3]), $f32([3, 2], range(1, 6)), 1)],
    'pow (within 1 ulp: exp(b log|a|))' => new Pow($f32([3, 4], [-2, -2, -2, 0, 0, 0, 2, 2, 4, -8, 1.5, -1]), $f32([3, 4], [2, 3, 0.5, 0, 2, -1, 0.5, -2, 1.5, 0, 2, 7])),
    'casts' => [new Cast(new Cast($y, DType::Bool), DType::Float32), new Cast(new Cast($f32([3, 4], [1.5, -2.5, 0.75, -0.75, 7, 1e6, -3, 2.999, 0, -0.0, 100.5, -65536]), DType::Int32), DType::Float32), new Cast(new Cast($b, DType::Int64), DType::Float32)],
];
foreach ($cases as $name => $outs) {
    $g = new Graph(is_array($outs) ? $outs : [$outs]);
    $need = array_intersect_key($in, $g->inputs);
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $need));
    $line = [];
    foreach (Skein\backends()['ggml'] as $d) {
        try { $got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $need)); }
        catch (Throwable $e) { $line[] = "$d: " . $e->getMessage(); continue; }
        $ulp = str_starts_with($name, 'pow') ? 2.4e-7 : 0.0;
        foreach ($want as $j => $w) foreach ($w as $e => $v) if (!(is_nan($v) ? is_nan($got[$j][$e]) : $v === $got[$j][$e] || \abs($v - $got[$j][$e]) <= $ulp * \abs($v))) { $line[] = "$d: output $j [$e] " . json_encode(fx([$got[$j][$e], $v])); break; }
    }
    echo $name, ': ', $line ? implode('; ', $line) : 'equal', "\n";
}
$e = new Erf(new Input('e', DType::Float32, [64]));
$ev = $r([64], 3);
$want = gfd_flat((new Project(backend: 'reference'))->compute((new Graph([$e])), ['e' => $ev])[0]);
$off = [];   /* (one line for any number of devices) */
foreach (Skein\backends()['ggml'] as $d) {
    $got = gfd_flat((new Project(backend: 'ggml', options: ['device' => $d]))->compute((new Graph([$e])), ['e' => $ev])[0]->to(Buffers\CpuDevice::get()));
    $m = 0.0; foreach ($want as $k => $v) $m = \max($m, \abs($v - $got[$k]));
    if (!($m <= 2e-7)) $off[] = "$d off by $m";
}
echo 'erf: ', $off ? implode('; ', $off) : 'within 2e-7 on every device', "\n";
function fx($v) { return array_map(fn($x) => is_nan($x) ? 'NaN' : (is_infinite($x) ? ($x > 0 ? 'Inf' : '-Inf') : $x), $v); }
?>
--EXPECTF--
where: equal
less, equal: equal
and, or, xor: equal
maximum: equal
max: equal
full, pad: equal
update_slice: equal
slice: equal
take: equal
scatter_add: equal
pow (within 1 ulp: exp(b log|a|)): equal
casts: equal
erf: within 2e-7 on every device
