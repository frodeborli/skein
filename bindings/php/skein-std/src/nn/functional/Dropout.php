<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Cast, Expression, Less, Where};
use Skein\train\Rng;

/**
 * Dropout (training): each element kept with probability 1 - p, scaled by 1 / (1 - p); the mask from $rng (Philox: the same mask on every backend
 * for the same seed and offset). Not training, or p = 0: x. $training: a bool, or a Bool Expression (the layers' shared Input 'training'), both
 * computed then and one chosen.
 */
final class Dropout extends Expression
{
    public function __construct(Tensor|Expression $x, float $p, Rng $rng, bool|Expression $training = true)
    {
        if ($training === false || $p == 0.0) {
            parent::__construct($x);
            return;
        }
        $keep = new Cast(new Less($p, $rng->uniform($x->shape->toArray())), $x->dtype);
        $y = $p >= 1.0 ? $x * 0.0 : $x * $keep * (1.0 / (1.0 - $p));
        parent::__construct($training === true ? $y : new Where($training, $y, $x));
    }
}
