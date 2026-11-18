<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** vector norms along $axis (null: all axes): $ord 2 (Euclidean), 1, INF, -INF, or any other p > 0 */
final class Norm extends Expression
{
    public function __construct(Tensor|Expression $x, float $ord = 2, int|array|null $axis = null, bool $keepdims = false)
    {
        parent::__construct(match (true) {
            $ord == 2 => new Sqrt(new Sum($x * $x, $axis, $keepdims)),
            $ord == 1 => new Sum(new Abs($x), $axis, $keepdims),
            $ord == INF => new Max(new Abs($x), $axis, $keepdims),
            $ord == -INF => new Min(new Abs($x), $axis, $keepdims),
            $ord > 0 => new Pow(new Sum(new Pow(new Abs($x), $ord), $axis, $keepdims), 1 / $ord),
            default => throw new \ValueError("Norm: no norm of order $ord"),
        });
    }
}
