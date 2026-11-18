<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{DType, Tensor};
use Skein\Expression;

/**
 * AdamW (Loshchilov and Hutter; torch.optim.AdamW's definition, without amsgrad), the named operation adamw (a backend's optimizer kernel, ggml's):
 *
 *   p <- p - lr * weight_decay * p;  m <- beta1 m + (1 - beta1) g;  v <- beta2 v + (1 - beta2) g^2;
 *   p <- p - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
 *
 * State "m.<name>", "v.<name>" (the dtype of the parameter); inputs "adamw.step", "adamw.lr", "adamw.beta1", "adamw.beta2", "adamw.eps",
 * "adamw.weight_decay" (Optimizer).
 */
final class AdamW extends Optimizer
{
    public function __construct(public float $lr = 1e-3, public float $beta1 = 0.9, public float $beta2 = 0.999,
        public float $eps = 1e-8, public float $weightDecay = 1e-2, ?float $clipNorm = null)
    {
        $this->clipNorm = $clipNorm;
    }

    protected function prefix(): string { return 'adamw'; }
    protected function slots(): array { return ['m', 'v']; }
    protected function hyperparameters(): array { return ['lr' => $this->lr, 'beta1' => $this->beta1, 'beta2' => $this->beta2, 'eps' => $this->eps, 'weight_decay' => $this->weightDecay]; }

    protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array
    {
        $r = new \Skein\Adamw($p, $g, $s['m'], $s['v'], $t, $this->h('lr'), $this->h('beta1'), $this->h('beta2'), $this->h('eps'), $this->h('weight_decay'));
        return ['p' => $r, 'm' => $r->m, 'v' => $r->v];
    }
}
