<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{Arange, BroadcastTo, Equal, Expression, Less, Reshape, Scan, Slice, Sqrt, Sum, Triu, Where};
use function Skein\linalg\internal\{mm, unit};

/**
 * QR by Householder reflections: a = Q R. $mode 'reduced' (Q [m, k], R [k, n], k = min(m, n)), 'complete' (Q [m, m], R [m, n]) or 'r' (R alone:
 * ->q is null and the object is R). The object is Q. R's diagonal has LAPACK's signs: a column already zero below the diagonal is left as it is,
 * else its diagonal is -sign(a_kk) |column|.
 */
final class Qr extends Expression
{
    /** Q, orthonormal columns (this object; null in mode 'r') */
    public readonly ?Expression $q;
    /** R, upper triangular */
    public readonly Expression $r;

    public function __construct(Tensor|Expression $a, string $mode = 'reduced')
    {
        if ($a->ndim < 2 || !$a->dtype->isFloatingPoint()) throw new \ValueError('Qr: a floating-point matrix expected');
        if (!in_array($mode, ['reduced', 'complete', 'r'], true)) throw new \ValueError("Qr: no mode '$mode'");
        [$m, $n] = array_slice($a->shape->toArray(), -2);
        $k = min($m, $n);
        $dt = $a->dtype;
        $batch = array_slice($a->shape->toArray(), 0, -2);
        $c = ['r' => $a + 0, 'q' => new BroadcastTo(new Eye($m, $dt), [...$batch, $m, $m])];
        if ($k > 0) $c = (new Scan(static function (array $c, callable $row) use ($m, $n, $k, $dt) {
            $kk = $row(new Arange(0, $k, 1, DType::Int64));
            $i = new Reshape(new Arange(0, $m, 1, DType::Int64), [$m, 1]);
            $x = new Where(new Less($i, $kk), 0, mm($c['r'], unit($n, $kk, $dt, true)));   // column k from row k down
            $em = unit($m, $kk, $dt, true);
            $xk = mm(new MatrixTranspose($em), $x);
            $sub = new Sum(new Where(new Equal($i, $kk), 0, $x * $x), -2, true);           // |below the diagonal|^2
            $alpha = new Where(new Less($xk, 0), 1, -1) * new Sqrt($xk * $xk + $sub);
            $v = $x - $alpha * $em;
            $vv = new Sum($v * $v, -2, true);
            $tau = new Where(new Equal($sub, 0), 0, 2 / new Where(new Equal($vv, 0), 1, $vv));   // (nothing below: no reflection)
            $vT = new MatrixTranspose($v);
            return [['r' => $c['r'] - $tau * $v * mm($vT, $c['r']), 'q' => $c['q'] - $tau * mm($c['q'], $v) * $vT], []];
        }, $c, $k))->carries;
        $r = new Triu($c['r']);
        $q = $c['q'];
        if ($mode !== 'complete') {
            $all = array_fill(0, count($batch), [null, null]);
            $r = new Slice($r, [...$all, [0, $k], [null, null]]);
            $q = $mode === 'r' ? null : new Slice($q, [...$all, [null, null], [0, $k]]);
        }
        parent::__construct($q ?? $r);
        /* (round 100) the one that is this object is served by __get: a property holding $this is a reference cycle */
        if ($q === null) { $this->q = null; unset($this->r); $this->itself = 'r'; } else { unset($this->q); $this->r = $r; $this->itself = 'q'; }
    }

    private string $itself;

    public function __get(string $name): mixed
    {
        if ($name === $this->itself) return $this;
        throw new \Error('Undefined property: ' . self::class . '::$' . $name);
    }

    public function __isset(string $name): bool
    {
        return $name === $this->itself;
    }
}
