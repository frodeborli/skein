<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\Tensor;

/**
 * The loss of a training step, as Trainer::step() and Optimizer::step() return it: lazy, as a PyTorch loss is. The step returns once its work is
 * queued on the device, so the host can prepare the next batch while the device computes; reading ->value is the sync point (PyTorch's loss.item()):
 * it waits for that step, once, and keeps the number. Inside a fiber with Skein\setup_async() the wait suspends only that fiber (Skein\ready()).
 * A device error of the step (an index out of range) is raised there, naming the step, or by the next step.
 *
 * @property-read float $value the loss before the update (waits for the step)
 */
final class Loss implements \Stringable
{
    private bool $read = false;

    /** @internal made by the optimizer's step ($v: the loss of a step that waited for it) */
    public function __construct(private readonly ?Tensor $t, private ?float $v = null) {}

    /** @internal the loss of a step that ran to its end before it returned */
    public static function resolved(float $v): self { return new self(null, $v); }

    /** @internal whether ->value was read: a loop that reads the loss of every step gains nothing from queued steps (Trainer::step() runs the next one to its end) */
    public function wasRead(): bool { return $this->read; }

    public function __get(string $name): float
    {
        if ($name !== 'value') throw new \Error("Undefined property: " . self::class . "::\$$name");
        $this->read = true;
        if ($this->v === null) {
            if (\Fiber::getCurrent()) \Skein\ready($this->t);   /* (in a fiber the fiber waits, the others run; elsewhere the read below waits itself: no pipe, no waiter thread) */
            $this->v = (float)$this->t->value;
        }
        return $this->v;
    }

    public function __isset(string $name): bool { return $name === 'value'; }

    /** whether the step is done: ->value then does not wait. Never waits */
    public function isReady(): bool { return $this->v !== null || \Skein\is_ready($this->t); }

    public function __toString(): string { return (string)$this->value; }
}
