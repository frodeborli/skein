<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\fft;

use Buffers\Tensor;
use Skein\Expression;
use function Skein\fft\internal\transform;

/** the inverse of Rfftn: Ifft over all but the last of $axes, then Irfft over the last ($s: the output's lengths) */
final class Irfftn extends Expression
{
    public function __construct(Tensor|Expression $re, Tensor|Expression|null $im = null, ?array $s = null, ?array $axes = null, string $norm = 'backward')
    {
        internal\split($re, $im);   /* (a complex input: its parts) */
        $axes = array_values($axes ?? ($s === null ? range(0, $re->ndim - 1) : range($re->ndim - count($s), $re->ndim - 1)));
        $k = count($axes) - 1;
        $im ??= $re * 0;
        for ($j = 0; $j < $k; $j++) [$re, $im] = transform($re, $im, $s[$j] ?? null, $axes[$j], $norm, true);
        parent::__construct(new Irfft($re, $im, $s[$k] ?? null, $axes[$k], $norm));
    }
}
