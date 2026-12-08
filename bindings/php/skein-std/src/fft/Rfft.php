<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\{Expression, Slice};
use function Skein\fft\internal\transform;

/** the transform of a real input, its n/2 + 1 non-negative frequencies (see Fft) */
final class Rfft extends Expression
{
    use Result;

    public function __construct(Tensor|Expression $x, ?int $n = null, int $axis = -1, string $norm = 'backward')
    {
        [$re, $im] = transform($x, null, $n, $axis, $norm, false);
        $nd = $x->ndim;
        $ax = $axis < 0 ? $axis + $nd : $axis;
        $len = $n ?? $x->shape[$ax];
        $r = array_fill(0, $nd, [null, null]);
        $r[$ax] = [0, intdiv($len, 2) + 1];
        $this->result(new Slice($re, $r), new Slice($im, $r), false);
    }
}
