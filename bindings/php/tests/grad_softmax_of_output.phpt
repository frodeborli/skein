--TEST--
grad() (compiler 4): softmax's gradient is made from its result y, as PyTorch's (dx = y (dy - sum(y dy))): the backward keeps y, not x, and
softmax is not run again. Values on the reference backend and on every ggml device, Float32 and BFloat16, a scale and a broadcast mask (a row
masked to -1e4 everywhere: uniform, Float32 only: in BFloat16 such a row keeps a few bits of x, which the devices round differently), odd widths,
a middle axis
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Add, Cast, Graph, Input, Mul, Softmax, Sum};
use function Skein\grad;

function ops(Skein\Expression $e): array   /* the operations of $e's graph, counted */
{
    $seen = new SplObjectStorage(); $n = []; $st = [$e];
    while ($st) { $x = array_pop($st); if ($seen->offsetExists($x)) continue; $seen[$x] = true; $n[$x->op->value] = ($n[$x->op->value] ?? 0) + 1; foreach ($x->operands as $o) if ($o instanceof Skein\Expression) $st[] = $o; }
    return $n;
}
$targets = ['reference' => null];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets["ggml $d"] = $d;
foreach ([[[3, 5, 9], -1, DType::Float32], [[3, 5, 9], -1, DType::BFloat16], [[4, 7, 33], 1, DType::Float32], [[2, 6, 130], -1, DType::BFloat16]] as [$shape, $axis, $dt]) {
    [$A, $R, $C] = $shape; $n = $A * $R * $C;
    $xv = array_map(fn($i) => sin($i * 0.71) * 3.0, range(0, $n - 1));
    $mv = array_map(fn($i) => ($dt === DType::Float32 && intdiv($i, $C) === 1) || $i % 3 === 0 ? -1e4 : 0.0, range(0, $R * $C - 1));   /* (Float32: row 1 every one masked) */
    $rv = array_map(fn($i) => cos($i * 0.37), range(0, $n - 1));
    $x = new Input('x', DType::Float32, $shape); $m = new Input('m', DType::Float32, [1, $R, $C]); $r = new Input('r', DType::Float32, $shape);
    $xs = $dt === DType::Float32 ? $x : new Cast($x, $dt);
    $s = new Add(new Mul($xs, 0.5), new Cast($m, $dt));
    $g = grad(new Sum(new Mul(new Cast(new Softmax($s, $axis), DType::Float32), $r)), ['x' => $x]);
    $o = ops($g['x']);
    printf("%s %s axis %d: softmax_grad %d, softmax %d (its result read)\n", json_encode($shape), $dt->name, $axis, $o['softmax_grad'] ?? 0, $o['softmax'] ?? 0);
    /* the sums: z = 0.5 x + m along the axis, y = softmax(z), dx = 0.5 y (r - sum(y r)) */
    $f32 = fn(float $v) => unpack('g', pack('g', $v))[1];
    $bf = function (float $v) use ($f32) { $u = unpack('V', pack('g', $v))[1]; $u = ($u + 0x7fff + (($u >> 16) & 1)) & 0xffff0000; return unpack('g', pack('V', $u))[1]; };
    $rd = $dt === DType::Float32 ? $f32 : $bf;
    $want = array_fill(0, $n, 0.0); $ax = $axis < 0 ? 2 : $axis; $len = $shape[$ax];
    $idx = fn($a, $b, $c) => ($a * $R + $b) * $C + $c;
    for ($a = 0; $a < $A; $a++) for ($b = 0; $b < ($ax === 2 ? $R : 1); $b++) for ($c = 0; $c < ($ax === 2 ? 1 : $C); $c++) {
        $at = fn($k) => $ax === 2 ? $idx($a, $b, $k) : $idx($a, $k, $c);
        $mi = fn($k) => $ax === 2 ? $b * $C + $k : $k * $C + $c;
        $z = []; for ($k = 0; $k < $len; $k++) $z[] = $rd($rd(0.5 * $rd($xv[$at($k)])) + $rd($mv[$mi($k)]));   /* (in the scores' dtype: a row masked to -1e4 keeps little of x) */
        $mx = max($z); $e = array_map(fn($v) => exp($v - $mx), $z); $se = array_sum($e); $y = array_map(fn($v) => $v / $se, $e);
        $d = 0.0; for ($k = 0; $k < $len; $k++) $d += $y[$k] * $rv[$at($k)];
        for ($k = 0; $k < $len; $k++) $want[$at($k)] = 0.5 * $y[$k] * ($rv[$at($k)] - $d);
    }
    $tol = $dt === DType::Float32 ? 1e-5 : 3e-2;
    $vals = ['x' => T(DType::Float32, $shape, $xv), 'm' => T(DType::Float32, [1, $R, $C], $mv), 'r' => T(DType::Float32, $shape, $rv)];
    $bad = [];
    foreach ($targets as $name => $d) {
        $p = $d === null ? new Skein\Project(backend: 'reference') : new Skein\Project(backend: 'ggml', options: ['device' => $d]);
        $gg = new Graph($g);
        $t = $p->compute($gg, array_intersect_key($vals, $gg->inputs))[0];
        $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
        $flat = []; array_walk_recursive($a, function ($v) use (&$flat) { $flat[] = $v; });
        $e = 0; foreach ($want as $i => $v) $e += (int)!(abs($flat[$i] - $v) <= $tol * max(0.1, abs($v)) + $tol * 0.05);
        if ($e || count($flat) !== $n) $bad[] = "$name: $e of $n wrong";
    }
    echo $bad ? implode("\n", $bad) : "  every target's gradient as the sums", "\n";
}
?>
--EXPECT--
[3,5,9] Float32 axis -1: softmax_grad 1, softmax 1 (its result read)
  every target's gradient as the sums
[3,5,9] BFloat16 axis -1: softmax_grad 1, softmax 1 (its result read)
  every target's gradient as the sums
[4,7,33] Float32 axis 1: softmax_grad 1, softmax 1 (its result read)
  every target's gradient as the sums
[2,6,130] BFloat16 axis -1: softmax_grad 1, softmax 1 (its result read)
  every target's gradient as the sums
