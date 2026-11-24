<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\data;

/**
 * The next batches made while the device computes. step($fn) runs $fn(batch) (a training step: Optimizer::step(), a compute()) inside a Fiber with
 * a Skein\setup_async() waiter: on a backend that runs asynchronously (pjrt, ggml) compute() gives control to the waiter while the work
 * runs, and the waiter makes the next batches (up to $depth ahead) before it waits for the job. Elsewhere it is a plain call: the batches are made
 * between the steps. The batches and the Loader's position are the same as without it; state() is the position of the next batch step() will use
 * (the batches made ahead are made again after a restore, identically).
 *
 *   $pf = new Prefetch($loader);
 *   foreach (range(1, $steps) as $s) $loss = $pf->step(fn(Batch $b) => $opt->step($graph, $values, $state, $s, $b->inputs));
 */
final class Prefetch
{
    /** @var list<array{Batch, array}> batches made ahead, each with the loader's state before it */
    private array $ahead = [];
    /** seconds spent making batches: during the device's work (hidden) and between the steps (exposed) */
    public float $hidden = 0.0, $exposed = 0.0;

    public function __construct(public readonly Loader $loader, public readonly int $depth = 1)
    {
    }

    public function step(callable $fn): mixed
    {
        $t = microtime(true);
        [$b] = $this->ahead ? array_shift($this->ahead) : [$this->loader->next()];
        $this->exposed += microtime(true) - $t;
        \Skein\setup_async(function ($stream) {
            $r = [$stream]; $w = $e = null;
            while (count($this->ahead) < $this->depth && stream_select($r, $w, $e, 0) === 0) {   /* the device still works: one more batch */
                $t = microtime(true);
                $s = $this->loader->state();
                $this->ahead[] = [$this->loader->next(), $s];
                $this->hidden += microtime(true) - $t;
                $r = [$stream];
            }
            $r = [$stream];
            stream_select($r, $w, $e, null);
        });
        try {
            $f = new \Fiber($fn);
            $f->start($b);
            return $f->getReturn();
        } finally {
            \Skein\setup_async(null);
        }
    }

    /** the position of the next batch step() uses (for a checkpoint) */
    public function state(): array
    {
        return $this->ahead ? $this->ahead[0][1] : $this->loader->state();
    }

    /** back to a saved position: the batches made ahead are dropped */
    public function restore(array $s): void
    {
        $this->ahead = [];
        $this->loader->restore($s);
    }
}
