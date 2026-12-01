<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\linalg;

use Buffers\{DType, Tensor};
use Skein\{Arange, Expression, Full, Less, Reshape, Scan, Sqrt, Where};
use function Skein\linalg\internal\{mm, square, unit};

/** the lower triangular L of a = L L^T (upper: U^T U, U = L^T), a symmetric positive definite (else NaN): column k of L per step */
final class Cholesky extends Expression
{
    public function __construct(Tensor|Expression $a, bool $upper = false)
    {
        $n = square($a, 'Cholesky');
        $dt = $a->dtype;
        $a = ($a + new MatrixTranspose($a)) * 0.5;
        $c = (new Scan(static function (array $c, callable $row) use ($n, $dt) {
            $k = $row(new Arange(0, $n, 1, DType::Int64));
            $i = new Reshape(new Arange(0, $n, 1, DType::Int64), [$n, 1]);
            $col = mm($c['a'], unit($n, $k, $dt, true));                           // a[:, k]
            $akk = mm(unit($n, $k, $dt, false), $col);                              // a[k, k]
            $l = new Where(new Less($i, $k), 0, $col / new Sqrt($akk));             // column k of L
            return [['a' => $c['a'] - $l * new MatrixTranspose($l), 'l' => $c['l'] + $l * unit($n, $k, $dt, false)], []];
        }, ['a' => $a, 'l' => new Full($a->shape->toArray(), 0, $dt)], $n))->carries;
        parent::__construct($upper ? new MatrixTranspose($c['l']) : $c['l']);
    }
}
