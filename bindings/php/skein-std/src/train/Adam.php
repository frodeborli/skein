<?php
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\Expression;
use function Skein\{cast, maximum, minimum, sqrt, sum, pow, where, less};

/**
 * Adam (torch.optim.Adam, without amsgrad): weight decay added to the gradient (L2), not decoupled as AdamW's.
 *   g <- g + wd p;  m <- b1 m + (1 - b1) g;  v <- b2 v + (1 - b2) g^2;  p <- p - lr (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)
 */
final class Adam extends Optimizer
{
    public function __construct(public float $lr = 1e-3, public float $beta1 = 0.9, public float $beta2 = 0.999, public float $eps = 1e-8, public float $weightDecay = 0.0, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'adam'; }
    protected function slots(): array { return ['m', 'v']; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'beta1' => $this->beta1, 'beta2' => $this->beta2, 'eps' => $this->eps, 'weight_decay' => $this->weightDecay]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $g = $g + $p * self::as($this->h('weight_decay'), $p);
        /* (the rest is adamw's update with no decoupled decay: the named operation, its scalars in Float64) */
        [$p2, $m, $v] = \Skein\adamw($p, $g, $s['m'], $s['v'], $t, $this->h('lr'), $this->h('beta1'), $this->h('beta2'), $this->h('eps'), $this->h('lr') * 0.0);
        return ['p' => $p2, 'm' => $m, 'v' => $v];
    }
}
