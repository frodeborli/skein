--TEST--
grad() (widen round 6): the gradient of a matrix (a weight) under a batched product x [B, N, K] @ w [K, M] is one product with the batch folded
into the contraction, not B weight-sized products and a sum over the batch; the same values, on the reference backend and on every ggml device,
also with a symbolic batch (whose sizes are known in the run only: the sum over the batch kept)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph, MatMul, Sum, Mul};
use function Skein\grad;

function ops(Skein\Expression $e): array   /* the operations of $e's graph, counted */
{
    $seen = new SplObjectStorage(); $n = []; $st = [$e];
    while ($st) { $x = array_pop($st); if ($seen->offsetExists($x)) continue; $seen[$x] = true; $n[$x->op->value] = ($n[$x->op->value] ?? 0) + 1; foreach ($x->operands as $o) if ($o instanceof Skein\Expression) $st[] = $o; }
    return $n;
}
[$B, $N, $K, $M] = [3, 5, 4, 6];
$xv = array_map(fn($i) => (($i * 7) % 11 - 5) * 0.125, range(0, $B * $N * $K - 1));
$wv = array_map(fn($i) => (($i * 5) % 9 - 4) * 0.25, range(0, $K * $M - 1));
$rv = array_map(fn($i) => (($i * 3) % 7 - 3) * 0.5, range(0, $B * $N * $M - 1));
/* d/dw sum(r * (x @ w)) = sum over b, n of x[b, n, k] r[b, n, m] */
$want = [];
for ($k = 0; $k < $K; $k++) for ($m = 0; $m < $M; $m++) {
    $s = 0.0;
    for ($b = 0; $b < $B; $b++) for ($n = 0; $n < $N; $n++) $s += $xv[($b * $N + $n) * $K + $k] * $rv[($b * $N + $n) * $M + $m];
    $want[] = $s;
}
$targets = ['reference' => null];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets["ggml $d"] = $d;
foreach (['static' => $B, 'symbolic' => 'batch'] as $kind => $bd) {
    $x = new Input('x', DType::Float32, [$bd, $N, $K]);
    $w = new Input('w', DType::Float32, [$K, $M]);
    $r = new Input('r', DType::Float32, [$bd, $N, $M]);
    $g = grad(new Sum(new Mul(new MatMul($x, $w), $r)), [$w])[0];
    $n = ops($g);
    if ($kind === 'static') echo "$kind: matmul ", $n['matmul'] ?? 0, ', sum ', $n['sum'] ?? 0, "\n";   /* (a symbolic batch keeps the sum over it) */
    $vals = ['x' => T(DType::Float32, [$B, $N, $K], $xv), 'w' => T(DType::Float32, [$K, $M], $wv), 'r' => T(DType::Float32, [$B, $N, $M], $rv)];
    $bad = [];
    foreach ($targets as $name => $d) {
        $p = $d === null ? new Skein\Project(backend: 'reference') : new Skein\Project(backend: 'ggml', options: ['device' => $d]);
        $gg = new Graph(['g' => $g]);
        $got = $p->compute($gg, array_intersect_key($vals, $gg->inputs))[0];
        $got = ($got->buffer->device->hostAccessible ? $got : $got->to(Buffers\CpuDevice::get()))->toArray();
        $flat = []; array_walk_recursive($got, function ($v) use (&$flat) { $flat[] = $v; });
        $e = 0; foreach ($want as $i => $v) $e += (int)(abs($flat[$i] - $v) > 1e-4 * max(1.0, abs($v)));
        if ($e || count($flat) !== count($want)) $bad[] = "$name: $e wrong";
    }
    echo $bad ? implode("\n", $bad) : "$kind: every target as the sum over the batch", "\n";
}
?>
--EXPECT--
static: matmul 1, sum 0
static: every target as the sum over the batch
symbolic: every target as the sum over the batch
