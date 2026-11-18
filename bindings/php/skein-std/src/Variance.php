<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;
use function Skein\internal\reduced_count;

/**
 * The variance along $axis (null: all axes): the mean squared deviation, the sum divided by n - $correction (NumPy's ddof: 0, the default of NumPy
 * and JAX; torch.var's default is 1)
 */
final class Variance extends Expression
{
    public function __construct(Tensor|Expression $x, int|array|null $axis = null, bool $keepdims = false, int $correction = 0)
    {
        $d = $x - new Mean($x, $axis, true);
        parent::__construct(new Sum($d * $d, $axis, $keepdims) / (reduced_count($x, $axis) - $correction));
    }
}
