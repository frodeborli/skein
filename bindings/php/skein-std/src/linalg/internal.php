<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Helpers of the classes of Skein\linalg, not part of the API (they may change without notice): full-precision products, unit vectors, the
 * Jacobi rounds of Eigh and Svd, and the other pieces several of the factorisations share.
 *
 * @internal
 */

namespace Skein\linalg\internal;

use Buffers\{DType, Tensor};
use Skein\{Abs, Arange, Argmax, BitwiseAnd, BroadcastTo, Cast, Equal, Expression, Less, MatMul, Max, Pad, Precision, Prod, Reshape, Scan, Slice, Sort, Sqrt,
    Sum, Take, TakeAlongAxis, Where};
use Skein\linalg\{Diagonal, Eye, LuFactor, MatrixTranspose, Qr};

/** a matrix product at full Float32 precision (precision 'highest', whatever the graph's): the algorithms here assume it, as LAPACK does */
function mm(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return new MatMul($a, $b, Precision::Highest);
}

/** a square matrix's size, after checking that it is one */
function square(Tensor|Expression $a, string $fn): int
{
    if ($a->ndim < 2) throw new \ValueError("$fn: a matrix (at least 2 axes) expected, " . $a->ndim . ' given');
    [$n, $m] = array_slice($a->shape->toArray(), -2);
    if ($n !== $m) throw new \ValueError("$fn: a square matrix expected, [$n, $m] given");
    if (!$a->dtype->isFloatingPoint()) throw new \ValueError("$fn: a floating-point matrix expected, " . $a->dtype->name . ' given');
    return $n;
}

/** the unit vector e_k of length $n as a row [1, n] or a column [n, 1] (k: the scan's 0-d Int64 step) */
function unit(int $n, Tensor|Expression $k, DType $dt, bool $column): Expression
{
    return new Reshape(new Cast(new Equal(new Arange(0, $n, 1, DType::Int64), $k), $dt), $column ? [$n, 1] : [1, $n]);
}

/** the determinant from LU: the permutation's sign times the product of U's diagonal */
function det_lu(Tensor|Expression $a): Expression
{
    $lu = new LuFactor($a);
    return new Reshape($lu->sign, array_slice($lu->sign->shape->toArray(), 0, -2)) * new Prod(new Diagonal($lu->u), -1);
}

/** per element, the product of the others along the last axis, right where elements are zero (no division by them) */
function products_of_others(Expression $s): Expression
{
    $zero = new Equal($s, 0);
    $nz = new Where($zero, 1, $s);
    $p = new Prod($nz, -1, true);
    $z = new Sum(new Cast($zero, $s->dtype), -1, true);
    return new Where(new Equal($z, 0), $p / $nz, new Where(new BitwiseAnd(new Equal($z, 1), $zero), $p, 0));
}

/** numpy's broadcasting of two shapes */
function broadcast_shape(array $a, array $b): array
{
    $n = max(count($a), count($b));
    $a = [...array_fill(0, $n - count($a), 1), ...$a];
    $b = [...array_fill(0, $n - count($b), 1), ...$b];
    $r = [];
    for ($i = 0; $i < $n; $i++) {
        if ($a[$i] !== $b[$i] && $a[$i] !== 1 && $b[$i] !== 1) throw new \ValueError('the batch shapes [' . implode(', ', $a) . '] and [' . implode(', ', $b) . '] do not broadcast');
        $r[] = $a[$i] === 1 ? $b[$i] : $a[$i];
    }
    return $r;
}

/* ---- Jacobi: the round-robin schedule of disjoint pairs (every pair once a sweep, n/2 of them a round) ---- */

/** [p, q]: Int64 [sweeps * (N - 1), N / 2] each (N: n rounded up to even; the extra index pairs with no column) */
function jacobi_schedule(int $n, int $sweeps): array
{
    $N = $n + $n % 2;
    $players = range(0, $N - 1);
    $p = $q = [];
    for ($s = 0; $s < $sweeps; $s++) for ($round = 0; $round < $N - 1; $round++) {
        for ($j = 0; $j < $N / 2; $j++) { $x = $players[$j]; $y = $players[$N - 1 - $j]; $p[] = min($x, $y); $q[] = max($x, $y); }
        $players = [$players[0], $players[$N - 1], ...array_slice($players, 1, $N - 2)];   // the first stays, the rest rotate
    }
    $t = fn($v) => \Buffers\Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [$sweeps * ($N - 1), $N / 2]);
    return [$t($p), $t($q)];
}

/** the sweeps: a fixed number, enough for Float32/Float64 at the sizes a scan runs (Jacobi converges quadratically) */
function jacobi_sweeps(int $n): int
{
    return 6 + (int)ceil(log(max(2, $n), 2));
}

/** the rotation matrices [..., N, N] of a round: c and s [..., N/2] for the pairs p, q (J[p,p] = J[q,q] = c, J[p,q] = s, J[q,p] = -s) */
function rotations(Tensor|Expression $p, Tensor|Expression $q, Expression $c, Expression $s, int $N, DType $dt): Expression
{
    $h = intdiv($N, 2);
    $oh = fn($idx) => new Cast(new Equal(new Reshape($idx, [$h, 1]), new Reshape(new Arange(0, $N, 1, DType::Int64), [1, $N])), $dt);   // [N/2, N]
    [$op, $oq] = [$oh($p), $oh($q)];
    [$opT, $oqT] = [new MatrixTranspose($op), new MatrixTranspose($oq)];
    $col = fn($v) => new Reshape($v, [...$v->shape->toArray(), 1]);
    return mm($opT, $col($c) * $op) + mm($oqT, $col($c) * $oq) + mm($opT, $col($s) * $oq) - mm($oqT, $col($s) * $op);
}

/** c, s that zero the off-diagonal entry of [[app, apq], [apq, aqq]] (Golub and Van Loan's symmetric Schur decomposition) */
function schur2(Expression $app, Expression $aqq, Expression $apq): array
{
    $zero = new Equal($apq, 0);
    $theta = ($aqq - $app) / (2 * new Where($zero, 1, $apq));
    $t = new Where(new Less($theta, 0), -1, 1) / (new Abs($theta) + new Sqrt($theta * $theta + 1));
    $t = new Where($zero, 0, $t);
    $c = 1 / new Sqrt($t * $t + 1);
    return [$c, $t * $c];
}

/** each column signed so that its largest |component| (the first of equal ones) is positive: the signs [..., 1, n] */
function column_signs(Expression $v): Expression
{
    $i = new Reshape(new Argmax(new Abs($v), -2), [...array_slice($v->shape->toArray(), 0, -2), 1, $v->shape[$v->ndim - 1]]);
    return new Where(new Less(new TakeAlongAxis($v, $i, -2), 0), -1, 1);
}

/** the eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix, without the gradient rule: [w, v] */
function eigh_jacobi(Tensor|Expression $a): array
{
    $n = $a->shape[$a->ndim - 1];
    $dt = $a->dtype;
    $N = $n + $n % 2;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $all = array_fill(0, count($batch), [0, 0]);
    $A = $N > $n ? new Pad($a, [...$all, [0, 1], [0, 1]]) : $a + 0;
    $V = new BroadcastTo(new Eye($N, $dt), [...$batch, $N, $N]);
    [$ps, $qs] = jacobi_schedule($n, jacobi_sweeps($n));
    $c = (new Scan(function (array $c, callable $row) use ($ps, $qs, $N, $dt) {
        [$p, $q] = [$row($ps), $row($qs)];
        $d = new Sum($c['a'] * new Eye($N, $dt), -1);
        $flat = new Reshape($c['a'], [...array_slice($c['a']->shape->toArray(), 0, -2), $N * $N]);
        [$cs, $sn] = schur2(new Take($d, $p, -1), new Take($d, $q, -1), new Take($flat, $p * $N + $q, -1));
        $j = rotations($p, $q, $cs, $sn, $N, $dt);
        return [['a' => mm(mm(new MatrixTranspose($j), $c['a']), $j), 'v' => mm($c['v'], $j)], []];
    }, ['a' => $A, 'v' => $V], $ps->shape[0]))->carries;
    $sel = array_fill(0, count($batch), [null, null]);
    $sorted = new Sort(new Slice(new Sum($c['a'] * new Eye($N, $dt), -1), [...$sel, [0, $n]]), -1);
    $v = new Slice($c['v'], [...$sel, [0, $n], [0, $n]]);
    $v = new TakeAlongAxis($v, new BroadcastTo(new Reshape($sorted->indices, [...$batch, 1, $n]), [...$batch, $n, $n]), -1);
    return [$sorted->values, $v * column_signs($v)];
}

/** F with F[i][j] = 1 / (x[j] - x[i]) off the diagonal, 0 on it and where x[i] = x[j] (a degenerate pair) */
function inverse_gaps(Expression $x): Expression
{
    $d = new Reshape($x, [...$x->shape->toArray(), 1]);
    $g = new MatrixTranspose($d) - $d;
    return new Where(new Equal($g, 0), 0, 1 / new Where(new Equal($g, 0), 1, $g));
}

/** one-sided Jacobi (Hestenes) for m >= n, without the gradient rule: [U [m, n], S [n] descending, V [n, n]] */
function svd_jacobi(Tensor|Expression $a): array
{
    [$m, $n] = array_slice($a->shape->toArray(), -2);
    $dt = $a->dtype;
    $N = $n + $n % 2;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $all = array_fill(0, count($batch), [0, 0]);
    $W = $N > $n ? new Pad($a, [...$all, [0, 0], [0, 1]]) : $a + 0;
    $V = new BroadcastTo(new Eye($N, $dt), [...$batch, $N, $N]);
    [$ps, $qs] = jacobi_schedule($n, jacobi_sweeps($n));
    $c = (new Scan(function (array $c, callable $row) use ($ps, $qs, $N, $dt) {
        [$p, $q] = [$row($ps), $row($qs)];
        $wp = new Take($c['w'], $p, -1);
        $wq = new Take($c['w'], $q, -1);
        [$cs, $sn] = schur2(new Sum($wp * $wp, -2), new Sum($wq * $wq, -2), new Sum($wp * $wq, -2));   // the rotation of (W^T W)'s pair
        $j = rotations($p, $q, $cs, $sn, $N, $dt);
        return [['w' => mm($c['w'], $j), 'v' => mm($c['v'], $j)], []];
    }, ['w' => $W, 'v' => $V], $ps->shape[0]))->carries;
    $sel = array_fill(0, count($batch), [null, null]);
    $w = new Slice($c['w'], [...$sel, [null, null], [0, $n]]);
    $v = new Slice($c['v'], [...$sel, [0, $n], [0, $n]]);
    $sorted = new Sort(new Sqrt(new Sum($w * $w, -2)), -1, true);
    $s = $sorted->values;
    $order = fn(int $rows) => new BroadcastTo(new Reshape($sorted->indices, [...$batch, 1, $n]), [...$batch, $rows, $n]);
    $w = new TakeAlongAxis($w, $order($m), -1);
    $v = new TakeAlongAxis($v, $order($n), -1);
    /* U: W's columns over S; where S is (near) zero, an orthonormal completion: QR of [U | e_j], each Q column signed as the U column it replaces */
    $eps = $dt === DType::Float64 ? 2.2e-16 : ($dt === DType::Float32 ? 1.2e-7 : 1e-3);
    $tiny = new Less(new Reshape($s, [...$batch, 1, $n]), new Reshape(new Max($s, -1, true), [...$batch, 1, 1]) * ($eps * max($m, $n)));
    $u0 = new Where($tiny, new Eye($m, $dt, $n), $w / new Reshape(new Where(new Equal($s, 0), 1, $s), [...$batch, 1, $n]));
    $qr = new Qr($u0);
    $u = $qr->q * new Reshape(new Where(new Less(new Diagonal($qr->r), 0), -1, 1), [...$batch, 1, $n]);
    $sg = column_signs($u);
    return [$u * $sg, $s, $v * $sg];
}
