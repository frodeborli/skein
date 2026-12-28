<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

/**
 * A learning-rate schedule: lr(k), the rate of step k (0, 1, ...; set it on the optimizer before the step: $opt->lr = $s->lr($k), the rate is an input
 * of the graph). The formulas of PyTorch's schedulers (torch.optim.lr_scheduler, the value after k calls of scheduler.step()).
 */
abstract class Schedule
{
    abstract public function lr(int $k): float;

    /** a constant rate */
    public static function constant(float $lr): self
    {
        return new class($lr) extends Schedule { public function __construct(private float $lr) {} public function lr(int $k): float { return $this->lr; } };
    }

    /** LinearLR: from start_factor to end_factor of $lr over $steps steps (PyTorch's total_iters), then end_factor (linear warmup: start small, end 1) */
    public static function linear(float $lr, float $startFactor, float $endFactor, int $steps): self
    {
        return new class($lr, $startFactor, $endFactor, $steps) extends Schedule {
            public function __construct(private float $lr, private float $s, private float $e, private int $n) {}
            public function lr(int $k): float { return $this->lr * ($k >= $this->n ? $this->e : $this->s + ($this->e - $this->s) * $k / $this->n); }
        };
    }

    /** CosineAnnealingLR (its closed form, T_max = $steps, eta_min = $minLr): minLr + (lr - minLr) (1 + cos(pi k / steps)) / 2 */
    public static function cosine(float $lr, int $steps, float $minLr = 0.0): self
    {
        return new class($lr, $steps, $minLr) extends Schedule {
            public function __construct(private float $lr, private int $t, private float $min) {}
            public function lr(int $k): float { return $this->min + ($this->lr - $this->min) * (1 + cos(M_PI * $k / $this->t)) / 2; }
        };
    }

    /**
     * The rate rises in a straight line from 0 to $lr (the peak) over the first $warmup steps, then falls along half a cosine toward 0 at step $steps,
     * never below $minLr, and stays there (transformers' get_cosine_schedule_with_warmup, with a floor; a LambdaLR).
     * The first step (k = 0) has the rate 0, as HF's step / warmup does: that step changes nothing
     */
    public static function warmupCosine(float $lr, int $warmup, int $steps, float $minLr = 0.0): self
    {
        return new class($lr, $warmup, $steps, $lr > 0 ? $minLr / $lr : 0.0) extends Schedule {
            public function __construct(private float $lr, private int $w, private int $t, private float $min) {}
            public function lr(int $k): float
            {
                if ($k < $this->w) return $this->lr * $k / max(1, $this->w);
                $p = ($k - $this->w) / max(1, $this->t - $this->w);
                return $this->lr * max($this->min, 0.5 * (1 + cos(M_PI * min(1.0, $p))));
            }
        };
    }
}
