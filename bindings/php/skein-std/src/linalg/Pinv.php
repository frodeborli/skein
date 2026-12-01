<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{CustomVjp, Equal, Expression, Less, Max, Reshape, Where};
use function Skein\linalg\internal\mm;

/**
 * The pseudo-inverse: V diag(1/S) U^T over the singular values above $rtol * max(S) (default max(m, n) * eps, as numpy and torch). The gradient is
 * the analytic one of a matrix of constant rank (Golub and Pereyra), as JAX's.
 */
final class Pinv extends Expression
{
    public function __construct(Tensor|Expression $a, ?float $rtol = null)
    {
        if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('Pinv: a floating-point matrix expected');
        [$m, $n] = array_slice($a->shape->toArray(), -2);
        $eps = $a->dtype === DType::Float64 ? 2.2e-16 : ($a->dtype === DType::Float32 ? 1.2e-7 : 1e-3);
        $rtol ??= max($m, $n) * $eps;
        parent::__construct(new CustomVjp(static function (array $x) use ($rtol) {
            $svd = new Svd($x['a'], false);
            $s = $svd->s;
            $keep = new Less(new Reshape(new Max($s, -1, true), [...array_slice($s->shape->toArray(), 0, -1), 1]) * $rtol, $s);
            $si = new Where($keep, 1 / new Where(new Equal($s, 0), 1, $s), 0);
            return mm(new MatrixTranspose($svd->vh) * new Reshape($si, [...array_slice($si->shape->toArray(), 0, -1), 1, $si->shape[$si->ndim - 1]]), new MatrixTranspose($svd->u));
        }, static function (array $x, Expression $p, Expression $g) use ($m, $n) {
            /* dA = -P^T G P^T + (I - A P) G^T P P^T + P^T P G^T (I - P A), P = pinv(A) [n, m], G its cotangent */
            $a = $x['a'];
            $pt = new MatrixTranspose($p);
            $gt = new MatrixTranspose($g);
            $ap = mm($a, $p);
            $pa = mm($p, $a);
            $da = -mm(mm($pt, $g), $pt) + mm(mm(new Eye($m, $a->dtype) - $ap, $gt), mm($p, $pt)) + mm(mm($pt, $p), mm($gt, new Eye($n, $a->dtype) - $pa));
            return ['a' => $da];
        }, ['a' => $a]));
    }
}
