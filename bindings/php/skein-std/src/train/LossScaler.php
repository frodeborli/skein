<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

/**
 * Dynamic loss scaling for training in Float16 (torch.amp.GradScaler's rule): the loss is multiplied by $scale before the gradients are taken, so
 * that small gradients do not underflow Float16, and the gradients are divided by it again before the update. A step whose gradients are not
 * all finite (the scale was too large: they overflowed) changes nothing (parameters and optimizer state stay) and halves the scale; after
 * $interval steps in a row without overflow the scale doubles. BFloat16 and Float32 have Float32's range and need none.
 *
 * Set it on an optimizer ($opt->lossScaler = new LossScaler()) before graph(): the graph then has the input "<prefix>.loss_scale" and the
 * output "finite", and step() updates the scale.
 */
final class LossScaler
{
    /** the steps skipped so far (their gradients overflowed) */
    public int $skipped = 0;
    private int $good = 0;

    public function __construct(public float $scale = 65536.0, public readonly float $growth = 2.0, public readonly float $backoff = 0.5,
        public readonly int $interval = 2000)
    {
    }

    /** after a step: its gradients were all finite or not */
    public function update(bool $finite): void
    {
        if (!$finite) {
            $this->scale *= $this->backoff;
            $this->good = 0;
            $this->skipped++;
        } elseif (++$this->good >= $this->interval) {
            $this->scale *= $this->growth;
            $this->good = 0;
        }
    }
}
