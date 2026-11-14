<?php
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\Expression;
use function Skein\{cast, maximum, minimum, sqrt, sum, pow, where, less};

/**
 * SGD (torch.optim.SGD): with weight decay, momentum, dampening and Nesterov momentum.
 *   g <- g + wd p;  b <- momentum b + (1 - dampening) g (the first step: b <- g);  g <- nesterov ? g + momentum b : b;  p <- p - lr g
 * State "b.<name>" (with momentum). Inputs "sgd.lr", "sgd.momentum", "sgd.dampening", "sgd.weight_decay", "sgd.step".
 */
final class SGD extends Optimizer
{
    public function __construct(public float $lr = 1e-2, public float $momentum = 0.0, public float $dampening = 0.0, public float $weightDecay = 0.0, public readonly bool $nesterov = false,
        ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
        if ($nesterov && ($momentum <= 0 || $dampening != 0)) throw new \ValueError('SGD: Nesterov momentum needs a momentum and no dampening');
    }

    protected function prefix(): string { return 'sgd'; }
    protected function slots(): array { return $this->momentum != 0.0 ? ['b'] : []; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'momentum' => $this->momentum, 'dampening' => $this->dampening, 'weight_decay' => $this->weightDecay]; }
    public function config(): array { return parent::config() + ['nesterov' => $this->nesterov]; }
    protected function derived(): array { return ['one_minus_dampening' => 1.0 - $this->dampening]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $g = $g + $p * self::as($this->h('weight_decay'), $p);
        if (!$this->slots()) return ['p' => $p - $g * self::as($this->h('lr'), $p)];
        $mu = self::as($this->h('momentum'), $p);
        $b = where(less($t, 1.5), $g, $s['b'] * $mu + $g * self::as($this->h('one_minus_dampening'), $p));   /* (torch: the buffer starts as the first gradient) */
        $d = $this->nesterov ? $g + $mu * $b : $b;
        return ['p' => $p - $d * self::as($this->h('lr'), $p), 'b' => $b];
    }
}
