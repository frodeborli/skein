<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\{Cast, Expression, Less};

/**
 * Lion (Chen et al. 2023, "Symbolic Discovery of Optimization Algorithms"; lion-pytorch's update):
 *   c <- b1 m + (1 - b1) g;  p <- p (1 - lr wd) - lr sign(c);  m <- b2 m + (1 - b2) g
 */
final class Lion extends Optimizer
{
    public function __construct(public float $lr = 1e-4, public float $beta1 = 0.9, public float $beta2 = 0.99, public float $weightDecay = 0.0, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'lion'; }
    protected function slots(): array { return ['m']; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'beta1' => $this->beta1, 'beta2' => $this->beta2, 'weight_decay' => $this->weightDecay]; }
    protected function derived(): array { return ['one_minus_beta1' => 1.0 - $this->beta1, 'one_minus_beta2' => 1.0 - $this->beta2, 'decay' => 1.0 - $this->lr * $this->weightDecay]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $b1 = $this->h('beta1');
        $b2 = $this->h('beta2');
        $c = $s['m'] * self::as($b1, $p) + $g * self::as($this->h('one_minus_beta1'), $p);
        $sign = new Cast(new Less(0.0, $c), $p->dtype) - new Cast(new Less($c, 0.0), $p->dtype);
        $p2 = $p * self::as($this->h('decay'), $p) - $sign * self::as($this->h('lr'), $p);
        return ['p' => $p2, 'm' => $s['m'] * self::as($b2, $p) + $g * self::as($this->h('one_minus_beta2'), $p)];
    }
}
