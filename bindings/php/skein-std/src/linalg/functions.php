<?php
/**
 * Linear algebra (numpy.linalg, torch.linalg, jax.numpy.linalg): compositions of libskein's primitives, so every backend runs them and grad()
 * differentiates them. No new primitive: each factorisation is the textbook algorithm written as a scan() over its columns (or Jacobi rounds),
 * whose body is a few matrix products and masks. A matrix is the last two axes; every leading axis is a batch.
 *
 *   cholesky, triangular_solve      column by column (n steps of O(n^2))
 *   lu (partial pivoting)           column by column, the pivot the first largest |value| (as LAPACK's getrf)
 *   qr                              Householder reflections, LAPACK's sign convention (R's diagonal may be negative)
 *   eigh, svd                       Jacobi rotations in parallel rounds (n/2 disjoint pairs a round), a fixed number of sweeps; their gradients are
 *                                   the analytic ones (custom_vjp), as JAX's
 *   det, slogdet, solve, inv        from lu;  pinv, lstsq: from svd (the minimum-norm solution; rank deficiency allowed)
 *
 * Conventions (where the libraries agree, theirs; else JAX's): cholesky and eigh read the symmetric part (a + a^T) / 2; a matrix that is not
 * positive definite gives NaN from cholesky (JAX; torch raises); eigenvalues ascend, singular values descend; each eigenvector, and each pair of
 * singular vectors, is signed so that its largest |component| (the first of equal ones) is positive (the libraries leave the sign to LAPACK).
 * The gradients of eigh and svd are those of distinct eigenvalues (singular values): within a degenerate space the vectors are not unique and
 * the cotangent of the vectors there is ignored (torch gives inf or NaN). Not provided: complex matrices, eig (non-symmetric), matrix functions.
 */

namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\Expression;
use function Skein\{abs, argmax, broadcast_to, cast, custom_vjp, equal, full, iota, less, logical_not, matmul, permute_dims, prod, reshape, scan, slice,
    sort, sqrt, sum, take, take_along_axis, triu, where, arange, sign, pad, bitwise_and};

/** a matrix product at full Float32 precision (precision 'highest', whatever the graph's): the algorithms here assume it, as LAPACK does */
function mm(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    return matmul($a, $b, 'highest');
}

/** the transpose of the last two axes */
function mT(Tensor|Expression $x): Expression
{
    $p = range(0, $x->ndim - 1);
    [$p[$x->ndim - 2], $p[$x->ndim - 1]] = [$p[$x->ndim - 1], $p[$x->ndim - 2]];
    return permute_dims($x, $p);
}

/** the identity matrix */
function eye(int $n, DType $dtype = DType::Float32, ?int $m = null): Expression
{
    return cast(equal(iota(2, 0, $n), iota(2, 1, $m ?? $n)), $dtype);
}

/** the diagonal of the last two axes, [..., min(n, m)] */
function diagonal(Tensor|Expression $x): Expression
{
    [$n, $m] = array_slice($x->shape->toArray(), -2);
    $k = min($n, $m);
    return sum(slice($x, [...array_fill(0, $x->ndim - 2, [null, null]), [0, $k], [0, $k]]) * eye($k, $x->dtype), -1);
}

/** a square matrix's size, after checking that it is one */
function square(Tensor|Expression $a, string $fn): int
{
    if ($a->ndim < 2) throw new \ValueError("$fn(): a matrix (at least 2 axes) expected, " . $a->ndim . ' given');
    [$n, $m] = array_slice($a->shape->toArray(), -2);
    if ($n !== $m) throw new \ValueError("$fn(): a square matrix expected, [$n, $m] given");
    if (!$a->dtype->isFloatingPoint()) throw new \ValueError("$fn(): a floating-point matrix expected, " . $a->dtype->name . ' given');
    return $n;
}

/** the unit vector e_k of length $n as a row [1, n] or a column [n, 1] (k: the scan's 0-d Int64 step) */
function unit(int $n, Tensor|Expression $k, DType $dt, bool $column): Expression
{
    return reshape(cast(equal(arange(0, $n, 1, DType::Int64), $k), $dt), $column ? [$n, 1] : [1, $n]);
}

/** the lower triangular L of a = L L^T (upper: U^T U, U = L^T), a symmetric positive definite (else NaN) */
function cholesky(Tensor|Expression $a, bool $upper = false): Expression
{
    $n = square($a, 'cholesky');
    $dt = $a->dtype;
    $a = ($a + mT($a)) * 0.5;
    [$c] = scan(function (array $c, callable $row) use ($n, $dt) {
        $k = $row(arange(0, $n, 1, DType::Int64));
        $i = reshape(arange(0, $n, 1, DType::Int64), [$n, 1]);
        $col = mm($c['a'], unit($n, $k, $dt, true));                       // a[:, k]
        $akk = mm(unit($n, $k, $dt, false), $col);                          // a[k, k]
        $l = where(less($i, $k), 0, $col / sqrt($akk));                         // column k of L
        return [['a' => $c['a'] - $l * mT($l), 'l' => $c['l'] + $l * unit($n, $k, $dt, false)], []];
    }, ['a' => $a, 'l' => full($a->shape->toArray(), 0, $dt)], $n);
    return $upper ? mT($c['l']) : $c['l'];
}

/**
 * x with a x = b (left) or x a = b, a triangular (only its triangle is read), b a matrix [..., n, k]: jax.lax.linalg.triangular_solve /
 * torch.linalg.solve_triangular. $transpose: with a^T; $unitDiagonal: a's diagonal taken as ones.
 */
function triangular_solve(Tensor|Expression $a, Tensor|Expression $b, bool $lower = true, bool $left = true, bool $transpose = false, bool $unitDiagonal = false): Expression
{
    $n = square($a, 'triangular_solve');
    if ($b->ndim < 2) throw new \ValueError('triangular_solve(): b must be a matrix [..., n, k]');
    if ($transpose) { $a = mT($a); $lower = !$lower; }
    if (!$left) return mT(triangular_solve(mT($a), mT($b), !$lower, true, false, $unitDiagonal));
    if ($b->shape[$b->ndim - 2] !== $n) throw new \ValueError("triangular_solve(): b has " . $b->shape[$b->ndim - 2] . " rows, a $n");
    $dt = $a->dtype;
    $x0 = full([...broadcast_shape(array_slice($a->shape->toArray(), 0, -2), array_slice($b->shape->toArray(), 0, -2)), $n, $b->shape[$b->ndim - 1]], 0, $dt);
    [$c] = scan(function (array $c, callable $row) use ($a, $b, $n, $dt, $unitDiagonal) {
        $k = $row(arange(0, $n, 1, DType::Int64));
        $er = unit($n, $k, $dt, false);
        $ak = mm($er, $c['a']);                                              // row k of a
        $t = mm($ak, $c['x']);                                               // the solved rows' part (x's row k is still 0)
        $xk = mm($er, $c['b']) - $t;
        if (!$unitDiagonal) $xk = $xk / mm($ak, unit($n, $k, $dt, true));
        return [['a' => $c['a'], 'b' => $c['b'], 'x' => $c['x'] + unit($n, $k, $dt, true) * $xk], []];
    }, ['a' => $unitDiagonal ? $a : $a + 0, 'b' => $b + 0, 'x' => $x0], $n, reverse: !$lower);
    return $c['x'];
}

/** LU with partial pivoting: [L (unit lower), U, the rows of a in the order of L U (Int64 [..., n]), the permutation's sign (+-1)] */
function lu_factor(Tensor|Expression $a): array
{
    $n = square($a, 'lu');
    $dt = $a->dtype;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $perm = broadcast_to(reshape(arange(0, $n, 1, DType::Int64), [$n, 1]), [...$batch, $n, 1]);
    [$c] = scan(function (array $c, callable $row) use ($n, $dt) {
        $k = $row(arange(0, $n, 1, DType::Int64));
        $i = reshape(arange(0, $n, 1, DType::Int64), [$n, 1]);
        $ec = unit($n, $k, $dt, true);
        $er = unit($n, $k, $dt, false);
        $cand = where(less($i, $k), -1, abs(mm($c['a'], $ec)));             // |a[i, k]| for i >= k
        $p = reshape(argmax($cand, -2), [...array_slice($cand->shape->toArray(), 0, -2), 1, 1]);   // the first largest
        $r = where(equal($i, $k), $p, where(equal($i, $p), $k, $i));             // rows k and p swapped
        $A = take_along_axis($c['a'], $r, -2);
        $L = take_along_axis($c['l'], $r, -2);
        $piv = mm($er, mm($A, $ec));
        $safe = where(equal($piv, 0), 1, $piv);
        $l = where(bitwise_and(less($k, $i), logical_not(equal($piv, 0))), mm($A, $ec) / $safe, 0);   // (a zero pivot: nothing to eliminate)
        return [['a' => $A - $l * mm($er, $A), 'l' => $L + $l * $er, 'perm' => take_along_axis($c['perm'], $r, -2),
            'sign' => $c['sign'] * where(equal($p, $k), 1, -1)], []];
    }, ['a' => $a + 0, 'l' => full($a->shape->toArray(), 0, $dt), 'perm' => $perm, 'sign' => full([...$batch, 1, 1], 1, $dt)], $n);
    return [$c['l'] + eye($n, $dt), triu($c['a']), reshape($c['perm'], [...$batch, $n]), $c['sign']];
}

/** a = P L U (torch.linalg.lu): [P, L, U] */
function lu(Tensor|Expression $a): array
{
    [$l, $u, $perm] = lu_factor($a);
    $n = $a->shape[$a->ndim - 1];
    $p = mT(cast(equal(reshape($perm, [...$perm->shape->toArray(), 1]), reshape(arange(0, $n, 1, DType::Int64), [1, $n])), $a->dtype));
    return [$p, $l, $u];
}

/**
 * The determinant, from LU. Its gradient is the transposed adjugate (the cofactors), from the SVD: U diag(prod_{j != i} s_j) V^T det(U) det(V),
 * which is right for a singular matrix as well (through LU, a zero pivot before the last one gives a wrong derivative)
 */
function det(Tensor|Expression $a): Expression
{
    square($a, 'det');
    return custom_vjp(fn(array $x) => det_lu($x['a']), function (array $x, Expression $d, Expression $g) {
        [$u, $s, $vh] = svd($x['a'], false);
        $sign = det_lu($u) * det_lu($vh);   /* (+-1: of orthogonal matrices) */
        $o = products_of_others($s);
        $cof = mm($u * reshape($o, [...array_slice($o->shape->toArray(), 0, -1), 1, $o->shape[$o->ndim - 1]]), $vh);
        $k = reshape($g * $sign, [...$g->shape->toArray(), 1, 1]);
        return ['a' => $cof * $k];
    }, ['a' => $a]);
}

/** the determinant from LU: the permutation's sign times the product of U's diagonal */
function det_lu(Tensor|Expression $a): Expression
{
    [, $u, , $s] = lu_factor($a);
    return reshape($s, array_slice($s->shape->toArray(), 0, -2)) * prod(diagonal($u), -1);
}

/** per element, the product of the others along the last axis, right where elements are zero (no division by them) */
function products_of_others(Expression $s): Expression
{
    $zero = equal($s, 0);
    $nz = where($zero, 1, $s);
    $p = prod($nz, -1, true);
    $z = sum(cast($zero, $s->dtype), -1, true);
    return where(equal($z, 0), $p / $nz, where(bitwise_and(equal($z, 1), $zero), $p, 0));
}

/** [sign, log|det|] (sign 0 and -inf for a singular matrix) */
function slogdet(Tensor|Expression $a): array
{
    [, $u, , $s] = lu_factor($a);
    $d = diagonal($u);
    return [reshape($s, array_slice($s->shape->toArray(), 0, -2)) * prod(sign($d), -1), sum(\Skein\log(abs($d)), -1)];
}

/** x with a x = b: b a matrix [..., n, k] or a batch of vectors [..., n] (b has one axis less than a), as torch.linalg.solve */
function solve(Tensor|Expression $a, Tensor|Expression $b): Expression
{
    $n = square($a, 'solve');
    $vec = $b->ndim === $a->ndim - 1;
    if ($vec) $b = reshape($b, [...$b->shape->toArray(), 1]);
    [$l, $u, $perm] = lu_factor($a);
    $batch = array_slice($perm->shape->toArray(), 0, -1);
    $bb = broadcast_to($b, [...broadcast_shape($batch, array_slice($b->shape->toArray(), 0, -2)), $n, $b->shape[$b->ndim - 1]]);
    $pb = take_along_axis($bb, broadcast_to(reshape($perm, [...$batch, $n, 1]), [...array_slice($bb->shape->toArray(), 0, -1), 1]), -2);
    $x = triangular_solve($u, triangular_solve($l, $pb, lower: true, unitDiagonal: true), lower: false);
    return $vec ? reshape($x, array_slice($x->shape->toArray(), 0, -1)) : $x;
}

/** the inverse (inf or NaN for a singular matrix) */
function inv(Tensor|Expression $a): Expression
{
    $n = square($a, 'inv');
    return solve($a, broadcast_to(eye($n, $a->dtype), $a->shape->toArray()));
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

/**
 * QR by Householder reflections: [Q, R] with a = Q R. $mode 'reduced' (Q [m, k], R [k, n], k = min(m, n)), 'complete' (Q [m, m], R [m, n]) or 'r'
 * (R alone). R's diagonal has LAPACK's signs: a column already zero below the diagonal is left as it is, else its diagonal is -sign(a_kk) |column|.
 */
function qr(Tensor|Expression $a, string $mode = 'reduced'): array|Expression
{
    if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('qr(): a floating-point matrix expected');
    if (!in_array($mode, ['reduced', 'complete', 'r'], true)) throw new \ValueError("qr(): no mode '$mode'");
    [$m, $n] = array_slice($a->shape->toArray(), -2);
    $k = min($m, $n);
    $dt = $a->dtype;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $c = ['r' => $a + 0, 'q' => broadcast_to(eye($m, $dt), [...$batch, $m, $m])];
    if ($k > 0) [$c] = scan(function (array $c, callable $row) use ($m, $n, $dt) {
        $kk = $row(arange(0, min($m, $n), 1, DType::Int64));
        $i = reshape(arange(0, $m, 1, DType::Int64), [$m, 1]);
        $x = where(less($i, $kk), 0, mm($c['r'], unit($n, $kk, $dt, true)));   // column k from row k down
        $em = unit($m, $kk, $dt, true);
        $xk = mm(mT($em), $x);
        $sub = sum(where(equal($i, $kk), 0, $x * $x), -2, true);                     // |below the diagonal|^2
        $alpha = where(less($xk, 0), 1, -1) * sqrt($xk * $xk + $sub);
        $v = $x - $alpha * $em;
        $vv = sum($v * $v, -2, true);
        $tau = where(equal($sub, 0), 0, 2 / where(equal($vv, 0), 1, $vv));        // (nothing below: no reflection)
        return [['r' => $c['r'] - $tau * $v * mm(mT($v), $c['r']), 'q' => $c['q'] - $tau * mm($c['q'], $v) * mT($v)], []];
    }, $c, $k);
    $r = triu($c['r']);
    if ($mode === 'complete') return [$c['q'], $r];
    $all = array_fill(0, count($batch), [null, null]);
    $r = slice($r, [...$all, [0, $k], [null, null]]);
    return $mode === 'r' ? $r : [slice($c['q'], [...$all, [null, null], [0, $k]]), $r];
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
    $oh = fn($idx) => cast(equal(reshape($idx, [$h, 1]), reshape(arange(0, $N, 1, DType::Int64), [1, $N])), $dt);   // [N/2, N]
    [$op, $oq] = [$oh($p), $oh($q)];
    $col = fn($v) => reshape($v, [...$v->shape->toArray(), 1]);
    return mm(mT($op), $col($c) * $op) + mm(mT($oq), $col($c) * $oq) + mm(mT($op), $col($s) * $oq) - mm(mT($oq), $col($s) * $op);
}

/** c, s that zero the off-diagonal entry of [[app, apq], [apq, aqq]] (Golub and Van Loan's symmetric Schur decomposition) */
function schur2(Expression $app, Expression $aqq, Expression $apq): array
{
    $zero = equal($apq, 0);
    $theta = ($aqq - $app) / (2 * where($zero, 1, $apq));
    $t = where(less($theta, 0), -1, 1) / (abs($theta) + sqrt($theta * $theta + 1));
    $t = where($zero, 0, $t);
    $c = 1 / sqrt($t * $t + 1);
    return [$c, $t * $c];
}

/** each column signed so that its largest |component| (the first of equal ones) is positive: the signs [..., 1, n] */
function column_signs(Expression $v): Expression
{
    $i = reshape(argmax(abs($v), -2), [...array_slice($v->shape->toArray(), 0, -2), 1, $v->shape[$v->ndim - 1]]);
    return where(less(take_along_axis($v, $i, -2), 0), -1, 1);
}

/** the eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix, without the gradient rule */
function eigh_jacobi(Tensor|Expression $a): array
{
    $n = $a->shape[$a->ndim - 1];
    $dt = $a->dtype;
    $N = $n + $n % 2;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $all = array_fill(0, count($batch), [0, 0]);
    $A = $N > $n ? pad($a, [...$all, [0, 1], [0, 1]]) : $a + 0;
    $V = broadcast_to(eye($N, $dt), [...$batch, $N, $N]);
    [$ps, $qs] = jacobi_schedule($n, jacobi_sweeps($n));
    [$c] = scan(function (array $c, callable $row) use ($ps, $qs, $N, $dt) {
        [$p, $q] = [$row($ps), $row($qs)];
        $d = sum($c['a'] * eye($N, $dt), -1);
        $flat = reshape($c['a'], [...array_slice($c['a']->shape->toArray(), 0, -2), $N * $N]);
        [$cs, $sn] = schur2(take($d, $p, -1), take($d, $q, -1), take($flat, $p * $N + $q, -1));
        $j = rotations($p, $q, $cs, $sn, $N, $dt);
        return [['a' => mm(mm(mT($j), $c['a']), $j), 'v' => mm($c['v'], $j)], []];
    }, ['a' => $A, 'v' => $V], $ps->shape[0]);
    $sel = [...array_fill(0, count($batch), [null, null])];
    $w = slice(sum($c['a'] * eye($N, $dt), -1), [...$sel, [0, $n]]);
    $v = slice($c['v'], [...$sel, [0, $n], [0, $n]]);
    [$w, $idx] = sort($w, -1);
    $v = take_along_axis($v, broadcast_to(reshape($idx, [...$batch, 1, $n]), [...$batch, $n, $n]), -1);
    return [$w, $v * column_signs($v)];
}

/** F with F[i][j] = 1 / (x[j] - x[i]) off the diagonal, 0 on it and where x[i] = x[j] (a degenerate pair) */
function inverse_gaps(Expression $x): Expression
{
    $n = $x->shape[$x->ndim - 1];
    $d = reshape($x, [...$x->shape->toArray(), 1]);
    $g = mT($d) - $d;
    return where(equal($g, 0), 0, 1 / where(equal($g, 0), 1, $g));
}

/** [eigenvalues ascending [..., n], eigenvectors [..., n, n] (columns)] of the symmetric part of a */
function eigh(Tensor|Expression $a): array
{
    square($a, 'eigh');
    return custom_vjp(fn(array $x) => eigh_jacobi(($x['a'] + mT($x['a'])) * 0.5), function (array $x, array $out, array $ct) {
        [$w, $v] = $out;
        [$gw, $gv] = $ct;
        $n = $w->shape[$w->ndim - 1];
        $inner = eye($n, $w->dtype) * reshape($gw, [...$gw->shape->toArray(), 1]) + inverse_gaps($w) * mm(mT($v), $gv);
        $g = mm(mm($v, $inner), mT($v));
        return ['a' => ($g + mT($g)) * 0.5];
    }, ['a' => $a]);
}

/** the eigenvalues alone */
function eigvalsh(Tensor|Expression $a): Expression
{
    return eigh($a)[0];
}

/** one-sided Jacobi (Hestenes) for m >= n: [U [m, n], S [n] descending, V [n, n]] */
function svd_jacobi(Tensor|Expression $a): array
{
    [$m, $n] = array_slice($a->shape->toArray(), -2);
    $dt = $a->dtype;
    $N = $n + $n % 2;
    $batch = array_slice($a->shape->toArray(), 0, -2);
    $all = array_fill(0, count($batch), [0, 0]);
    $W = $N > $n ? pad($a, [...$all, [0, 0], [0, 1]]) : $a + 0;
    $V = broadcast_to(eye($N, $dt), [...$batch, $N, $N]);
    [$ps, $qs] = jacobi_schedule($n, jacobi_sweeps($n));
    [$c] = scan(function (array $c, callable $row) use ($ps, $qs, $N, $dt) {
        [$p, $q] = [$row($ps), $row($qs)];
        $wp = take($c['w'], $p, -1);
        $wq = take($c['w'], $q, -1);
        [$cs, $sn] = schur2(sum($wp * $wp, -2), sum($wq * $wq, -2), sum($wp * $wq, -2));   // the rotation of (W^T W)'s pair
        $j = rotations($p, $q, $cs, $sn, $N, $dt);
        return [['w' => mm($c['w'], $j), 'v' => mm($c['v'], $j)], []];
    }, ['w' => $W, 'v' => $V], $ps->shape[0]);
    $sel = array_fill(0, count($batch), [null, null]);
    $w = slice($c['w'], [...$sel, [null, null], [0, $n]]);
    $v = slice($c['v'], [...$sel, [0, $n], [0, $n]]);
    $s = sqrt(sum($w * $w, -2));
    [$s, $idx] = sort($s, -1, true);
    $w = take_along_axis($w, broadcast_to(reshape($idx, [...$batch, 1, $n]), [...$batch, $m, $n]), -1);
    $v = take_along_axis($v, broadcast_to(reshape($idx, [...$batch, 1, $n]), [...$batch, $n, $n]), -1);
    /* U: W's columns over S; where S is (near) zero, an orthonormal completion: QR of [U | e_j], each Q column signed as the U column it replaces */
    $eps = $dt === DType::Float64 ? 2.2e-16 : ($dt === DType::Float32 ? 1.2e-7 : 1e-3);
    $tiny = less(reshape($s, [...$batch, 1, $n]), reshape(\Skein\max($s, -1, true), [...$batch, 1, 1]) * ($eps * max($m, $n)));
    $u0 = where($tiny, eye($m, $dt, $n), $w / reshape(where(equal($s, 0), 1, $s), [...$batch, 1, $n]));
    [$q, $r] = qr($u0);
    $u = $q * reshape(where(less(diagonal($r), 0), -1, 1), [...$batch, 1, $n]);
    $sg = column_signs($u);
    return [$u * $sg, $s, $v * $sg];
}

/**
 * The singular value decomposition: [U, S, Vh] with a = U diag(S) Vh (torch.linalg.svd, numpy.linalg.svd), S descending. $fullMatrices: U [m, m]
 * and Vh [n, n] (the extra vectors complete the bases; not unique, so no gradient goes through them), else U [m, k], Vh [k, n], k = min(m, n).
 */
function svd(Tensor|Expression $a, bool $fullMatrices = true): array
{
    if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('svd(): a floating-point matrix expected');
    [$m, $n] = array_slice($a->shape->toArray(), -2);
    if ($m < $n) {   /* the transpose's: U [m, m] is its Vh^T; then signed by U's columns (the convention), Vh's rows alike */
        [$v, $s, $uh] = svd(mT($a), $fullMatrices);
        $u = mT($uh);
        $sg = column_signs($u);
        $rows = mT($sg);                                                          // [..., m, 1]
        if ($fullMatrices) $rows = \Skein\concat([$rows, full([...array_slice($rows->shape->toArray(), 0, -2), $n - $m, 1], 1, $a->dtype)], -2);
        return [$u * $sg, $s, mT($v) * $rows];
    }
    [$u, $s, $v] = custom_vjp(fn(array $x) => svd_jacobi($x['a']), function (array $x, array $out, array $ct) use ($m, $n) {
        /* Townsend (2016), real: U [(F o (U^T dU - dU^T U)) S + diag(dS) + S (F o (V^T dV - dV^T V))] V^T + (I - U U^T) dU S^-1 V^T, F_ij = 1 / (s_j^2 - s_i^2) */
        [$u, $s, $v] = $out;
        [$gu, $gs, $gv] = $ct;
        $dt = $s->dtype;
        $S = fn($y) => $y * reshape($s, [...$s->shape->toArray(), 1]);      // diag(S) y
        $f = inverse_gaps($s * $s);
        $j = $f * (mm(mT($u), $gu) - mm(mT($gu), $u));
        $k = $f * (mm(mT($v), $gv) - mm(mT($gv), $v));
        $inner = mT($S(mT($j))) + eye($n, $dt) * reshape($gs, [...$gs->shape->toArray(), 1]) + $S($k);
        $g = mm(mm($u, $inner), mT($v));
        if ($m > $n) {
            $sinv = 1 / where(equal($s, 0), 1, $s);
            $proj = $gu - mm($u, mm(mT($u), $gu));
            $g = $g + mm($proj * reshape($sinv, [...array_slice($sinv->shape->toArray(), 0, -1), 1, $n]), mT($v));
        }
        return ['a' => $g];
    }, ['a' => $a]);
    if ($fullMatrices && $m > $n) {
        $batch = array_slice($a->shape->toArray(), 0, -2);
        [$q, $r] = qr(\Skein\concat([\Skein\stop_gradient($u), broadcast_to(eye($m, $a->dtype), [...$batch, $m, $m])], -1));
        $rest = slice($q, [...array_fill(0, count($batch), [null, null]), [null, null], [$n, $m]]);
        $u = \Skein\concat([$u, \Skein\stop_gradient($rest)], -1);
    }
    return [$u, $s, mT($v)];
}

/** the singular values alone, descending */
function svdvals(Tensor|Expression $a): Expression
{
    return svd($a, false)[1];
}

/**
 * The pseudo-inverse: V diag(1/S) U^T over the singular values above $rtol * max(S) (default max(m, n) * eps, as numpy and torch). The gradient is
 * the analytic one of a matrix of constant rank (Golub and Pereyra), as JAX's.
 */
function pinv(Tensor|Expression $a, ?float $rtol = null): Expression
{
    if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('pinv(): a floating-point matrix expected');
    [$m, $n] = array_slice($a->shape->toArray(), -2);
    $eps = $a->dtype === DType::Float64 ? 2.2e-16 : ($a->dtype === DType::Float32 ? 1.2e-7 : 1e-3);
    $rtol ??= max($m, $n) * $eps;
    return custom_vjp(function (array $x) use ($rtol) {
        [$u, $s, $vh] = svd($x['a'], false);
        $keep = less(reshape(\Skein\max($s, -1, true), [...array_slice($s->shape->toArray(), 0, -1), 1]) * $rtol, $s);
        $si = where($keep, 1 / where(equal($s, 0), 1, $s), 0);
        return mm(mT($vh) * reshape($si, [...array_slice($si->shape->toArray(), 0, -1), 1, $si->shape[$si->ndim - 1]]), mT($u));
    }, function (array $x, Expression $p, Expression $g) use ($m, $n) {
        /* dA = -P^T G P^T + (I - A P) G^T P P^T + P^T P G^T (I - P A), P = pinv(A) [n, m], G its cotangent */
        $a = $x['a'];
        $pt = mT($p);
        $ap = mm($a, $p);
        $pa = mm($p, $a);
        $da = -mm(mm($pt, $g), $pt) + mm(mm(eye($m, $a->dtype) - $ap, mT($g)), mm($p, $pt))
            + mm(mm($pt, $p), mm(mT($g), eye($n, $a->dtype) - $pa));
        return ['a' => $da];
    }, ['a' => $a]);
}

/** the least-squares solution of a x = b of the smallest norm (rank deficiency allowed): pinv(a) b; b [..., m, k] or [..., m] */
function lstsq(Tensor|Expression $a, Tensor|Expression $b, ?float $rcond = null): Expression
{
    $vec = $b->ndim === $a->ndim - 1;
    $x = mm(pinv($a, $rcond), $vec ? reshape($b, [...$b->shape->toArray(), 1]) : $b);
    return $vec ? reshape($x, array_slice($x->shape->toArray(), 0, -1)) : $x;
}
