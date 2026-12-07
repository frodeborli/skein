<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Mean, Reshape, Rsqrt, Variance, Where};

/**
 * Batch normalisation of x [N, C, ...] per channel (torch.nn.functional.batch_norm). Training: x normalised with the batch's mean and variance
 * (over every axis but C; the variance divided by the count), and the running statistics moved toward the batch's: (1 - momentum) running +
 * momentum batch (the variance divided by the count less one, as torch keeps it). Not training: x normalised with the running statistics.
 * Then times $weight, plus $bias ([C] each, optional). $training: a bool, or a Bool Expression (the layers' shared Input 'training'), both
 * computed then and one chosen. The object is the normalised x; ->mean and ->var are the running statistics after it (not training: those given).
 */
final class BatchNorm extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'y';

    /** the normalised x (this object) */
    public readonly Expression $y;
    /** the running mean after this batch (not training: $mean) */
    public readonly Tensor|Expression $mean;
    /** the running variance after this batch (not training: $var) */
    public readonly Tensor|Expression $var;

    public function __construct(Tensor|Expression $x, Tensor|Expression $mean, Tensor|Expression $var, Tensor|Expression|null $weight, Tensor|Expression|null $bias,
        bool|Expression $training, float $momentum = 0.1, float $eps = 1e-5)
    {
        if ($training instanceof Expression) {   /* (both, one chosen: the layers' Input 'training') */
            $t = new BatchNorm($x, $mean, $var, $weight, $bias, true, $momentum, $eps);
            $e = new BatchNorm($x, $mean, $var, $weight, $bias, false, $momentum, $eps);
            parent::__construct(new Where($training, $t, $e));
            unset($this->y);   /* (itself: ItselfAs) */
            $this->mean = new Where($training, $t->mean, $mean);
            $this->var = new Where($training, $t->var, $var);
            return;
        }
        $shape = $x->shape->toArray();
        $c = $shape[1];
        $at = array_fill(0, count($shape), 1);
        $at[1] = $c;   /* (a per-channel value against x: [1, C, 1, ...]) */
        $axes = array_values(array_diff(range(0, count($shape) - 1), [1]));
        if ($training && ($bias === null || $weight !== null) && !getenv('SKEIN_NO_BATCH_NORM_OP')) {
            /* (widen round 11) the named operation: a backend's kernels (two passes over x for the statistics, one for y; its gradient
             * batch_norm_grad likewise), else its decomposition, which is what this wrote before (SKEIN_NO_BATCH_NORM_OP=1: that, as before) */
            $bn = new \Skein\BatchNorm($x, $weight, $bias, $eps);
            $n = intdiv((int)array_product($shape), $c);
            parent::__construct($bn);
            unset($this->y);   /* (itself: ItselfAs) */
            $this->mean = $mean * (1.0 - $momentum) + $bn->mean * $momentum;
            $this->var = $var * (1.0 - $momentum) + $bn->var * ($momentum * $n / max(1, $n - 1));
            return;
        }
        if ($training) {
            $m = new Mean($x, $axes);
            $v = new Variance($x, $axes);
            $n = intdiv((int)array_product($shape), $c);
            [$useM, $useV] = [$m, $v];
            $mean = $mean * (1.0 - $momentum) + $m * $momentum;
            $var = $var * (1.0 - $momentum) + $v * ($momentum * $n / max(1, $n - 1));
        } else [$useM, $useV] = [$mean, $var];
        $y = ($x - new Reshape($useM, $at)) * new Reshape(new Rsqrt($useV + $eps), $at);
        if ($weight !== null) $y = $y * new Reshape($weight, $at);
        if ($bias !== null) $y = $y + new Reshape($bias, $at);
        parent::__construct($y);
        unset($this->y);   /* (itself: ItselfAs) */
        $this->mean = $mean;
        $this->var = $var;
    }
}
