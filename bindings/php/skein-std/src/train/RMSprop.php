<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\Tensor;
use Skein\{Expression, Sqrt};

/**
 * RMSprop (torch.optim.RMSprop): with weight decay, momentum and the centered variant.
 *   g <- g + wd p;  v <- alpha v + (1 - alpha) g^2;  centered: a <- alpha a + (1 - alpha) g, d = sqrt(v - a^2) + eps, else d = sqrt(v) + eps;
 *   momentum: b <- momentum b + g / d, p <- p - lr b; else p <- p - lr g / d
 * State "v.<name>" (and "a.<name>" centered, "b.<name>" with momentum). Inputs "rmsprop.lr", "rmsprop.alpha", ...
 */
final class RMSprop extends Optimizer
{
    public function __construct(public float $lr = 1e-2, public float $alpha = 0.99, public float $eps = 1e-8, public float $weightDecay = 0.0, public float $momentum = 0.0,
        public readonly bool $centered = false, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'rmsprop'; }
    protected function slots(): array { return ['v', ...($this->centered ? ['a'] : []), ...($this->momentum != 0.0 ? ['b'] : [])]; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'alpha' => $this->alpha, 'eps' => $this->eps, 'weight_decay' => $this->weightDecay, 'momentum' => $this->momentum]; }
    public function config(): array { return parent::config() + ['centered' => $this->centered]; }
    protected function derived(): array { return ['one_minus_alpha' => 1.0 - $this->alpha]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $g = $g + $p * self::as($this->h('weight_decay'), $p);
        $al = self::as($this->h('alpha'), $p); $om = self::as($this->h('one_minus_alpha'), $p);
        $out = ['v' => $s['v'] * $al + $g * $g * $om];
        $var = $out['v'];
        if ($this->centered) { $out['a'] = $s['a'] * $al + $g * $om; $var = $var - $out['a'] * $out['a']; }
        $step = $g / (new Sqrt($var) + self::as($this->h('eps'), $p));
        if ($this->momentum != 0.0) $step = $out['b'] = $s['b'] * self::as($this->h('momentum'), $p) + $step;
        return ['p' => $p - $step * self::as($this->h('lr'), $p)] + $out;
    }
}
