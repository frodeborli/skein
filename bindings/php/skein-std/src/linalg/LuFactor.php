<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{Abs, Arange, Argmax, BitwiseAnd, BroadcastTo, Equal, Expression, Full, Less, LogicalNot, Reshape, Scan, TakeAlongAxis, Triu, Where};
use function Skein\linalg\internal\{mm, square, unit};

/**
 * LU with partial pivoting, column by column, the pivot the first largest |value| (LAPACK's getrf): L (unit lower) and U with L U = the rows of
 * a in the order ->perm (Int64 [..., n]), and ->sign, the permutation's sign (+-1, [..., 1, 1]). The object is L.
 */
final class LuFactor extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'l';

    /** L, unit lower triangular (this object) */
    public readonly Expression $l;
    /** U, upper triangular */
    public readonly Expression $u;
    /** the rows of a in the order of L U, Int64 [..., n] */
    public readonly Expression $perm;
    /** the sign of the permutation, +-1 [..., 1, 1] */
    public readonly Expression $sign;

    public function __construct(Tensor|Expression $a)
    {
        $n = square($a, 'LuFactor');
        $dt = $a->dtype;
        $batch = array_slice($a->shape->toArray(), 0, -2);
        $perm = new BroadcastTo(new Reshape(new Arange(0, $n, 1, DType::Int64), [$n, 1]), [...$batch, $n, 1]);
        $c = (new Scan(static function (array $c, callable $row) use ($n, $dt) {
            $k = $row(new Arange(0, $n, 1, DType::Int64));
            $i = new Reshape(new Arange(0, $n, 1, DType::Int64), [$n, 1]);
            $ec = unit($n, $k, $dt, true);
            $er = unit($n, $k, $dt, false);
            $cand = new Where(new Less($i, $k), -1, new Abs(mm($c['a'], $ec)));             // |a[i, k]| for i >= k
            $p = new Reshape(new Argmax($cand, -2), [...array_slice($cand->shape->toArray(), 0, -2), 1, 1]);   // the first largest
            $r = new Where(new Equal($i, $k), $p, new Where(new Equal($i, $p), $k, $i));    // rows k and p swapped
            $A = new TakeAlongAxis($c['a'], $r, -2);
            $L = new TakeAlongAxis($c['l'], $r, -2);
            $piv = mm($er, mm($A, $ec));
            $safe = new Where(new Equal($piv, 0), 1, $piv);
            $l = new Where(new BitwiseAnd(new Less($k, $i), new LogicalNot(new Equal($piv, 0))), mm($A, $ec) / $safe, 0);   // (a zero pivot: nothing to eliminate)
            return [['a' => $A - $l * mm($er, $A), 'l' => $L + $l * $er, 'perm' => new TakeAlongAxis($c['perm'], $r, -2),
                'sign' => $c['sign'] * new Where(new Equal($p, $k), 1, -1)], []];
        }, ['a' => $a + 0, 'l' => new Full($a->shape->toArray(), 0, $dt), 'perm' => $perm, 'sign' => new Full([...$batch, 1, 1], 1, $dt)], $n))->carries;
        parent::__construct($c['l'] + new Eye($n, $dt));
        unset($this->l);   /* (itself: ItselfAs) */
        $this->u = new Triu($c['a']);
        $this->perm = new Reshape($c['perm'], [...$batch, $n]);
        $this->sign = $c['sign'];
    }
}
