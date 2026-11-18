<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\Tensor;
use Skein\{Expression, Sqrt};

/**
 * Adagrad (torch.optim.Adagrad):
 *   g <- g + wd p;  s <- s + g^2;  p <- p - lr / (1 + (t - 1) lr_decay) g / (sqrt(s + initial) + eps)
 * State "sum.<name>" (without the initial accumulator value, which is added where it is read). Inputs "adagrad.lr", "adagrad.lr_decay", ...
 */
final class Adagrad extends Optimizer
{
    public function __construct(public float $lr = 1e-2, public float $lrDecay = 0.0, public float $weightDecay = 0.0, public float $initialAccumulatorValue = 0.0,
        public float $eps = 1e-10, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'adagrad'; }
    protected function slots(): array { return ['sum']; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'lr_decay' => $this->lrDecay, 'weight_decay' => $this->weightDecay, 'initial_accumulator_value' => $this->initialAccumulatorValue, 'eps' => $this->eps]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $g = $g + $p * self::as($this->h('weight_decay'), $p);
        $sum = $s['sum'] + $g * $g;
        $clr = self::as($this->h('lr'), $p) / ((self::as($t, $p) - 1.0) * self::as($this->h('lr_decay'), $p) + 1.0);
        $d = new Sqrt($sum + self::as($this->h('initial_accumulator_value'), $p)) + self::as($this->h('eps'), $p);
        return ['p' => $p - $g / $d * $clr, 'sum' => $sum];
    }
}
