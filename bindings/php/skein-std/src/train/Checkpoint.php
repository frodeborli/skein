<?php
namespace Skein\train;

use Buffers\{Buffer, CpuDevice, Tensor};

/**
 * A training checkpoint as one safetensors file: the parameters ("param/<name>"), the optimizer's state ("state/<slot>.<name>") and in the
 * metadata the step, the Rng's seed and offset, the optimizer's class and hyperparameters (and anything the caller adds). Resuming from it continues
 * the same run: the same parameters, moments, step number (bias correction, schedule) and random numbers (Philox counters) as an uninterrupted run,
 * bit for bit on the reference backend.
 *
 *   Checkpoint::save($path, $step, $values, $state, $rng, $optimizer);
 *   $c = Checkpoint::load($path);   // $c->step, $c->values, $c->state (writable host tensors), $c->rng(), $c->metadata
 */
final class Checkpoint
{
    /**
     * @param array<string, Tensor> $values
     * @param array<string, Tensor> $state
     * @param array<string, string> $metadata
     */
    private function __construct(public readonly int $step, public readonly array $values, public readonly array $state, public readonly array $metadata)
    {
    }

    /**
     * @param array<string, Tensor> $values the parameters (on any device)
     * @param array<string, Tensor> $state the optimizer's state ("<slot>.<name>")
     * @param array<string, string> $metadata more, stored as given
     */
    public static function save(string $path, int $step, array $values, array $state = [], ?Rng $rng = null, ?Optimizer $optimizer = null, array $metadata = []): void
    {
        $host = fn(Tensor $t) => $t->to(CpuDevice::get());
        $tensors = [];
        foreach ($values as $n => $t) $tensors["param/$n"] = $host($t);
        foreach ($state as $n => $t) $tensors["state/$n"] = $host($t);
        $meta = ['format' => 'skein.checkpoint', 'step' => (string)$step] + $metadata;
        if ($rng) $meta += ['rng.seed' => (string)$rng->seed, 'rng.offset' => (string)$rng->offset];
        if ($optimizer) $meta += ['optimizer' => $optimizer::class, 'optimizer.config' => json_encode($optimizer->config(), JSON_THROW_ON_ERROR)];
        $tmp = "$path.tmp";
        \Skein\safetensors\save($tmp, $tensors, $meta);
        rename($tmp, $path);   /* (a crash while writing leaves the previous checkpoint) */
    }

    public static function load(string $path): self
    {
        $w = new \Skein\safetensors\Weights($path);
        $meta = $w->metadata[$path] ?? reset($w->metadata) ?: [];
        if (($meta['format'] ?? '') !== 'skein.checkpoint') throw new \RuntimeException("$path is not a Skein checkpoint");
        $values = $state = [];
        foreach ($w->names() as $n) {
            $t = $w->get($n);
            $copy = Buffer::fromString(\Skein\contiguous($t)->compute()->buffer->toString())->view($t->dtype, $t->shape->toArray());   /* writable, not the mapped file */
            if (str_starts_with($n, 'param/')) $values[substr($n, 6)] = $copy;
            elseif (str_starts_with($n, 'state/')) $state[substr($n, 6)] = $copy;
        }
        return new self((int)$meta['step'], $values, $state, $meta);
    }

    /** the Rng at the saved seed and offset (null: none was saved) */
    public function rng(): ?Rng
    {
        return isset($this->metadata['rng.seed']) ? new Rng((int)$this->metadata['rng.seed'], (int)$this->metadata['rng.offset']) : null;
    }
}
