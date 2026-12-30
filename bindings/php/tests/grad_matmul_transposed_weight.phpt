--TEST--
grad() (compiler 4): the gradient of a weight read through its transpose (x @ w^T, torch's Linear) is made in the weight's own layout, g^T x,
not as x^T g in the transpose's layout and permuted back (a copy of every weight a training step on a backend); x's gradient reads w as it is.
The same values on the reference backend and on every ggml device (Float32 products), for a batched x (folded into the contraction) and a matrix x
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph, MatMul, Sum, Mul, Permute};
use function Skein\grad;

function ops(Skein\Expression $e): array   /* the operations of $e's graph, counted */
{
    $seen = new SplObjectStorage(); $n = []; $st = [$e];
    while ($st) { $x = array_pop($st); if ($seen->offsetExists($x)) continue; $seen[$x] = true; $n[$x->op->value] = ($n[$x->op->value] ?? 0) + 1; foreach ($x->operands as $o) if ($o instanceof Skein\Expression) $st[] = $o; }
    return $n;
}
[$B, $N, $K, $M] = [3, 5, 4, 6];
$targets = ['reference' => null];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets["ggml $d"] = $d;
foreach (['batched' => [$B, $N], 'matrix' => [$B * $N]] as $kind => $lead) {
    $rows = array_product($lead);
    $xv = array_map(fn($i) => (($i * 7) % 11 - 5) * 0.125, range(0, $rows * $K - 1));
    $wv = array_map(fn($i) => (($i * 5) % 9 - 4) * 0.25, range(0, $M * $K - 1));
    $rv = array_map(fn($i) => (($i * 3) % 7 - 3) * 0.5, range(0, $rows * $M - 1));
    /* y = x w^T: d/dw[m][k] = sum over rows of r[row][m] x[row][k]; d/dx[row][k] = sum over m of r[row][m] w[m][k] */
    $want = ['w' => [], 'x' => []];
    for ($m = 0; $m < $M; $m++) for ($k = 0; $k < $K; $k++) { $s = 0.0; for ($q = 0; $q < $rows; $q++) $s += $rv[$q * $M + $m] * $xv[$q * $K + $k]; $want['w'][] = $s; }
    for ($q = 0; $q < $rows; $q++) for ($k = 0; $k < $K; $k++) { $s = 0.0; for ($m = 0; $m < $M; $m++) $s += $rv[$q * $M + $m] * $wv[$m * $K + $k]; $want['x'][] = $s; }
    $x = new Input('x', DType::Float32, [...$lead, $K]);
    $w = new Input('w', DType::Float32, [$M, $K]);
    $r = new Input('r', DType::Float32, [...$lead, $M]);
    $g = grad(new Sum(new Mul(new MatMul($x, new Permute($w, [1, 0])), $r)), ['w' => $w, 'x' => $x]);
    $nw = ops($g['w']); $nx = ops($g['x']);
    echo "$kind: permutes in w's gradient ", $nw['permute'] ?? 0, ", in x's ", $nx['permute'] ?? 0, "\n";
    $vals = ['x' => T(DType::Float32, [...$lead, $K], $xv), 'w' => T(DType::Float32, [$M, $K], $wv), 'r' => T(DType::Float32, [...$lead, $M], $rv)];
    $bad = [];
    foreach ($targets as $name => $d) {
        $p = $d === null ? new Skein\Project(backend: 'reference') : new Skein\Project(backend: 'ggml', options: ['device' => $d], matmulPrecision: 'highest');   /* (Float32 products: the sums exact here) */
        $gg = new Graph($g);
        $got = array_combine(array_keys($g), $p->compute($gg, array_intersect_key($vals, $gg->inputs)));
        foreach ($want as $k => $wa) {
            $t = $got[$k];
            $a = ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
            $flat = []; array_walk_recursive($a, function ($v) use (&$flat) { $flat[] = $v; });
            $e = 0; foreach ($wa as $i => $v) $e += (int)(abs($flat[$i] - $v) > 1e-4 * max(1.0, abs($v)));
            if ($e || count($flat) !== count($wa)) $bad[] = "$name $k: $e wrong";
        }
    }
    echo $bad ? implode("\n", $bad) : "$kind: every target's gradients as the sums", "\n";
}
?>
--EXPECT--
batched: permutes in w's gradient 1, in x's 0
batched: every target's gradients as the sums
matrix: permutes in w's gradient 1, in x's 0
matrix: every target's gradients as the sums
