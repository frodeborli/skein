<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\Tensor;
use Skein\{BroadcastTo, Concat, CustomVjp, Equal, Expression, Full, Reshape, Slice, StopGradient, Where};
use function Skein\linalg\internal\{column_signs, inverse_gaps, mm, svd_jacobi};

/**
 * The singular value decomposition a = U diag(S) Vh (torch.linalg.svd, numpy.linalg.svd): the object is U, ->s the singular values (descending),
 * ->vh. $fullMatrices: U [m, m] and Vh [n, n] (the extra vectors complete the bases; not unique, so no gradient goes through them), else U [m, k],
 * Vh [k, n], k = min(m, n). One-sided Jacobi rotations; the gradient is the analytic one (of distinct singular values), as JAX's.
 */
final class Svd extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'u';

    /** U (this object) */
    public readonly Expression $u;
    /** the singular values, descending */
    public readonly Expression $s;
    /** V^T */
    public readonly Expression $vh;

    public function __construct(Tensor|Expression $a, bool $fullMatrices = true)
    {
        if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('Svd: a floating-point matrix expected');
        [$m, $n] = array_slice($a->shape->toArray(), -2);
        if ($m < $n) {   /* the transpose's: U [m, m] is its Vh^T; then signed by U's columns (the convention), Vh's rows alike */
            $t = new Svd(new MatrixTranspose($a), $fullMatrices);
            $u = new MatrixTranspose($t->vh);
            $sg = column_signs($u);
            $rows = new MatrixTranspose($sg);                                                          // [..., m, 1]
            if ($fullMatrices) $rows = new Concat([$rows, new Full([...array_slice($rows->shape->toArray(), 0, -2), $n - $m, 1], 1, $a->dtype)], -2);
            [$u, $s, $vh] = [$u * $sg, $t->s, new MatrixTranspose($t->u) * $rows];
        } else {
            $r = (new CustomVjp(static fn(array $x) => svd_jacobi($x['a']), static function (array $x, array $out, array $ct) use ($m, $n) {
                /* Townsend (2016), real: U [(F o (U^T dU - dU^T U)) S + diag(dS) + S (F o (V^T dV - dV^T V))] V^T + (I - U U^T) dU S^-1 V^T, F_ij = 1 / (s_j^2 - s_i^2) */
                [$u, $s, $v] = $out;
                [$gu, $gs, $gv] = $ct;
                $S = static fn($y) => $y * new Reshape($s, [...$s->shape->toArray(), 1]);      // diag(S) y
                $f = inverse_gaps($s * $s);
                $j = $f * (mm(new MatrixTranspose($u), $gu) - mm(new MatrixTranspose($gu), $u));
                $k = $f * (mm(new MatrixTranspose($v), $gv) - mm(new MatrixTranspose($gv), $v));
                $inner = new MatrixTranspose($S(new MatrixTranspose($j))) + new Eye($n, $s->dtype) * new Reshape($gs, [...$gs->shape->toArray(), 1]) + $S($k);
                $g = mm(mm($u, $inner), new MatrixTranspose($v));
                if ($m > $n) {
                    $sinv = 1 / new Where(new Equal($s, 0), 1, $s);
                    $proj = $gu - mm($u, mm(new MatrixTranspose($u), $gu));
                    $g = $g + mm($proj * new Reshape($sinv, [...array_slice($sinv->shape->toArray(), 0, -1), 1, $n]), new MatrixTranspose($v));
                }
                return ['a' => $g];
            }, ['a' => $a]))->results;
            [$u, $s, $v] = $r;
            if ($fullMatrices && $m > $n) {   /* U's columns completed to a basis: QR of [U | I], no gradient through it */
                $batch = array_slice($a->shape->toArray(), 0, -2);
                $q = new Qr(new Concat([new StopGradient($u), new BroadcastTo(new Eye($m, $a->dtype), [...$batch, $m, $m])], -1));
                $rest = new Slice($q, [...array_fill(0, count($batch), [null, null]), [null, null], [$n, $m]]);
                $u = new Concat([$u, new StopGradient($rest)], -1);
            }
            $vh = new MatrixTranspose($v);
        }
        parent::__construct($u);
        unset($this->u);   /* (itself: ItselfAs) */
        $this->s = $s;
        $this->vh = $vh;
    }
}
