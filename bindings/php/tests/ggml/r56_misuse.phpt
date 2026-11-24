--TEST--
ggml: round 56's misuse findings (tools/fuzz/misuse.php) on every ggml device against the reference: indices computed in the graph out of range raise an exception after the run (clamp and flag), values of more than 4 dimensions sliced and broadcast in place, integers narrower than Int32 wrapped, C's and NumPy's pow, floor_divide and remainder at infinities and NaN, NaN in max, maximum and topk, empty and huge values, unknown devices, Int64 inputs beyond Int32
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project};
use Skein\{Add, Arange, BroadcastTo, Cast, Cos, CrossEntropy, Exp, FloorDivide, Full, Max, Maximum, Mul, Neg, Pow, Remainder, Reshape, Sin, Slice, Sqrt, Sub, Sum, Take, UpdateSlice};
function F(array $v, array $shape) { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
function L(array $v, array $shape) { return Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape); }
function flat($t) { $f = []; $a = $t->to(CpuDevice::get())->toArray(); array_walk_recursive($a, function ($x) use (&$f) { $f[] = is_float($x) && is_nan($x) ? 'nan' : (is_float($x) && is_infinite($x) ? ($x > 0 ? 'inf' : '-inf') : (is_float($x) ? round($x, 4) + 0.0 : $x)); }); return $f; }
function on(string $t): Project { return $t === 'reference' ? new Project(backend: 'reference') : new Project(backend: 'ggml', options: ['device' => $t]); }
$bad = [];
/* each case: on every ggml device as on the reference (the same values, or both an exception; $msg: the device's exception must match it) */
function check(string $what, array $outs, array $in, ?string $msg = null): void
{
    global $bad;
    $g = new Graph($outs);
    $res = fn($t) => (function () use ($g, $t, $in) { try { return array_map('flat', on($t)->compute($g, $in)); } catch (Throwable $e) { return $e; } })();
    $ref = $res('reference');
    foreach (Skein\backends()['ggml'] as $t) {
        $got = $res($t);
        if ($msg !== null) { if (!$got instanceof Throwable || !preg_match($msg, $got->getMessage())) $bad[] = "$what on $t: " . ($got instanceof Throwable ? $got->getMessage() : 'no exception: ' . json_encode($got)); continue; }
        if ($ref instanceof Throwable) { if (!$got instanceof Throwable) $bad[] = "$what on $t: a result where the reference refuses (" . $ref->getMessage() . ')'; continue; }
        if ($got instanceof Throwable) { $bad[] = "$what on $t: " . $got->getMessage(); continue; }
        if (json_encode($got) !== json_encode($ref)) $bad[] = "$what on $t: " . json_encode($got) . ' (the reference: ' . json_encode($ref) . ')';
    }
}
$x23 = F([1, 2, 3, 4, 5, 6], [2, 3]); $X = new Input('x', DType::Float32, [2, 3]);
$i2 = new Input('i', DType::Int64, [2]);
/* indices computed in the graph: clamped for the kernels and counted; an exception after the run (round 54: ggml-cpu aborted, the GPUs read out of range) */
$late = '/computed in the graph is out of range.*results are not valid/';
check('take() at computed indices out of range', [new Take($X, new Add($i2, 5), 1)], ['x' => $x23, 'i' => L([0, 1], [2])], $late);
check('take() at computed indices below the axis', [new Take($X, new Sub($i2, 9), 1)], ['x' => $x23, 'i' => L([0, 1], [2])], $late);
check('take() at computed indices in range', [new Take($X, new Add($i2, 1), 1)], ['x' => $x23, 'i' => L([0, 1], [2])]);
// (round 96) one index computed from a host input and a scalar: computed and checked on the host before the run (no guard to read back after it)
check('take() of an axis of 1 at a computed index 3', [new Take(new Input('y', DType::Float32, [1, 3]), new Add(new Input('j', DType::Int64, [1]), 3), 0)], ['y' => F([1, 2, 3], [1, 3]), 'j' => L([0], [1])], '/computed in the graph is out of range for an axis of 1 \(index 3, computed on the host before the run: nothing ran\)/');
/* round 57: indices of a known range (arange, topk's, constants and sums of them) are not guarded, unless out of range; one guard per index
 * however many read it; more than 64 indices are counted in the graph, fewer read back as they are */
check('take() at arange() + 1, out of range', [new Take($X, new Add(new Arange(0, 3, 1, DType::Int64), 1), 1)], ['x' => $x23], $late);
check('take() at arange() + 0, in range', [new Take($X, new Add(new Arange(0, 3, 1, DType::Int64), 0), 1)], ['x' => $x23]);
check('take() at topk() indices', [new Take(new Reshape($X, [6]), (new Skein\Topk(new Reshape($X, [6]), 2))->indices, 0)], ['x' => $x23]);
$w = new Input('w', DType::Int64, [100]); $w100 = L(array_map(fn($k) => $k % 3 + ($k % 7 === 0 ? 3 : 0), range(0, 99)), [100]);
check('take() at 100 computed indices, 15 out of range', [new Take($X, new Add($w, 0), 1)], ['x' => $x23, 'w' => $w100], '/out of range for an axis of 3 \(15 of them\)/');
check('the same computed indices read twice, one guard', [new Take($X, $s2 = new Add($i2, 2), 1), new Take(new Mul($X, 2.0), $s2, 1)], ['x' => $x23, 'i' => L([0, 1], [2])], '/out of range for an axis of 3 \(1 of them\)/');
check('update_slice() at a computed start out of range', [new UpdateSlice($X, new Full([1, 3], 9.0, DType::Float32), [new Add(new Input('s', DType::Int64, []), 3), 0])], ['x' => $x23, 's' => L([2], [])], '/outside an axis.*results are not valid/');
check('update_slice() at a computed start in range', [new UpdateSlice($X, new Full([1, 3], 9.0, DType::Float32), [new Sub(new Input('s', DType::Int64, []), 1), 0])], ['x' => $x23, 's' => L([2], [])]);
check('cross_entropy() with computed targets out of range', [new CrossEntropy($X, new Add($i2, 5))], ['x' => $x23, 'i' => L([0, 1], [2])], '/not a class.*results are not valid/');
/* more than 4 dimensions: a slice of the merged axes took row 0, and broadcast_to() tiled the merged axis (repeat_interleave at rank 7) */
$x7 = F(range(1, 12), [2, 1, 1, 1, 1, 2, 3]); $X7 = new Input('x', DType::Float32, [2, 1, 1, 1, 1, 2, 3]);
check('slice of axis 0 of rank 7', [new Slice($X7, [[1, 2]])], ['x' => $x7]);
check('slice of axis 0 of rank 5', [new Slice(new Input('x', DType::Float32, [2, 1, 1, 1, 6]), [[1, 2]])], ['x' => F(range(1, 12), [2, 1, 1, 1, 6])]);
check('repeat_interleave() of rank 7 (broadcast_to() of rank 8)', [new Reshape(new BroadcastTo(new Reshape($X7, [2, 1, 1, 1, 1, 1, 2, 3]), [2, 2, 1, 1, 1, 1, 2, 3]), [4, 1, 1, 1, 1, 2, 3])], ['x' => $x7]);
/* Int8, UInt8: arithmetic wrapped into the dtype (cast(neg(u8)) was -8, not 248) */
$U = new Input('u', DType::UInt8, [3]); $u = Buffer::fromString(pack('C*', 8, 200, 0))->view(DType::UInt8, [3]);
check('cast(neg(UInt8))', [new Cast(new Neg($U), DType::Float32)], ['u' => $u]);
check('cast(UInt8 + UInt8)', [new Cast(new Add($U, $U), DType::Float32)], ['u' => $u]);
check('cast(Int8 * Int8)', [new Cast(new Mul($C = new Input('c', DType::Int8, [2]), $C), DType::Float32)], ['c' => Buffer::fromString(pack('c*', 100, -128))->view(DType::Int8, [2])]);
/* infinities and NaN */
$A = new Input('a', DType::Float32, [9]); $B = new Input('b', DType::Float32, [9]);
$av = F([-INF, -2.25, INF, 1.5, -2.25, 1, -1, NAN, 0], [9]); $bv = F([-2.25, -INF, NAN, INF, INF, NAN, INF, 0, -3], [9]);
check('pow() at infinities and NaN', [new Pow($A, $B)], ['a' => $av, 'b' => $bv]);
$was = $bv->buffer->toString();
check('pow() at infinities and NaN, b also an output (ggml_clamp() is in place: round 56 clamped the input)', [new Pow($A, $B), new Add($B, 0.0)], ['a' => $av, 'b' => $bv]);
if ($bv->buffer->toString() !== $was) $bad[] = 'pow() changed its input';
check('floor_divide() at infinities and NaN', [new FloorDivide($A, $B), new FloorDivide($B, $A)], ['a' => $av, 'b' => $bv]);
check('remainder() at infinities and NaN', [new Remainder($A, $B), new Remainder($B, $A)], ['a' => $av, 'b' => $bv]);
$n = F([1, NAN, 3, INF, -INF, 2], [6]); $N = new Input('n', DType::Float32, [6]);
check('max(), maximum() with NaN', [new Max($N), new Maximum($N, 2.0), new Maximum(2.0, $N)], ['n' => $n]);
/* topk() of NaN: ggml's sort cannot place it, so an exception after the run (round 57: the two selects that ordered it as the reference does cost
 * the 27B's decode 5% at k=0, 10% at k=3); of infinities, the reference's order */
check('topk() with NaN', (fn($t) => [$t, $t->indices])(new Skein\Topk($N, 3)), ['n' => $n], '/NaN in what it orders.*results are not valid/');
check('topk() with infinities', (fn($t) => [$t, $t->indices])(new Skein\Topk($N, 3)), ['n' => F([1, -INF, 3, INF, -INF, 2], [6])]);
check('sin(), cos() of NaN and infinities (ggml-metal gave 0)', [new Sin($N), new Cos($N)], ['n' => $n]);
/* casts of NaN and infinities: to integers 0 (ggml gave INT_MIN), to BFloat16 NaN (ggml-vulkan rounded the GPU's NaN to -0) */
check('cast() of NaN and infinities to Int32, Int8, BFloat16', [new Cast($N, DType::Int32), new Cast($N, DType::Int8), new Cast($N, DType::BFloat16), new Cast(new Sqrt(new Neg($N)), DType::BFloat16)], ['n' => $n]);
/* empty and huge values */
check('exp() and sum() of an empty value', [new Exp($E = new Input('e', DType::Float32, [0, 3])), new Sum($E, [0])], ['e' => F([], [0, 3])]);
check('a broadcast to 2^41 times the input', [new Exp(new BroadcastTo($X, [1 << 20, 1 << 21, 2, 3]))], ['x' => $x23], '/./');
/* a run handed back to the reference (a strided input ggml does not read) after a host input was bound where it is: the next run wrote its input
 * into the first run's memory, freed by then (round 56: heap corruption, found under AddressSanitizer) */
foreach (Skein\backends()['ggml'] as $t) {
    $g2 = new Graph([new Add($S0 = new Input('s', DType::Float32, []), $M = new Input('m', DType::Float32, [2, 3]))]);
    $p2 = on($t);
    for ($r = 0; $r < 3; $r++) {
        $sv = F([$r], []); $mv = $r === 0 ? Buffer::fromString(pack('g*', ...range(1, 12)))->view(DType::Float32, [2, 3], [6, 2]) : F(range(1, 6), [2, 3]);
        $got = flat($p2->compute($g2, ['s' => $sv, 'm' => $mv])[0]);
        $want = $r === 0 ? [1, 3, 5, 7, 9, 11] : array_map(fn($v) => $v + $r, range(1, 6));
        if ($got != $want) $bad[] = "a run after one handed back on $t (run $r): " . json_encode($got);
        unset($sv, $mv);
    }
}
/* an unknown device; Int64 values beyond Int32 (held as Int32) */
try { (new Project(backend: 'ggml', options: ['device' => 'ggml-nope:7']))->compute((new Graph([new Exp($X)])), ['x' => $x23]); $bad[] = 'an unknown device: no exception'; }
catch (Throwable $e) { if (!str_contains($e->getMessage(), "no device 'ggml-nope:7'")) $bad[] = 'an unknown device: ' . $e->getMessage(); }
foreach (Skein\backends()['ggml'] as $t) {
    try { $r = flat(on($t)->compute(new Graph([new Add($i2, 1)]), ['i' => L([(1 << 40) + 1, 5], [2])])[0]); if ($r !== [(1 << 40) + 2, 6]) $bad[] = "Int64 beyond Int32 on $t: " . json_encode($r); }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'Int32')) $bad[] = "Int64 beyond Int32 on $t: " . $e->getMessage(); }
}
echo $bad ? implode("\n", $bad) . "\n" : "every case as the reference's on every ggml device\n";
?>
--EXPECT--
every case as the reference's on every ggml device
