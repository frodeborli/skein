<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{Buffer, CpuDevice, Tensor};
use Skein\Contiguous;

/**
 * A training checkpoint as one safetensors file: the parameters ("param/<name>"), the optimizer's state ("state/<slot>.<name>") and in the
 * metadata the step, the Rng's seed and offset, the optimizer's class and hyperparameters, the resolved policy of the training graph, the data loader's position (Skein\data\Loader::state(),
 * Prefetch::state()) and anything the caller adds. Resuming from it continues
 * the same run: the same parameters, moments, step number (bias correction, schedule) and random numbers (Philox counters) as an uninterrupted run,
 * bit for bit on the reference backend.
 *
 *   Checkpoint::save($values, $path, $step, $state, $rng, $optimizer);   // (values first, as Skein\save())
 *   $c = Checkpoint::load($path);   // $c->step, $c->values, $c->state (writable host tensors), $c->rng(), $c->loader(), $c->metadata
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
     * @param array|null $loader the data loader's position (Loader::state(), Prefetch::state())
     * @param ?array $policy the training graph's resolved settings (Project::stats(): the 'policy' of its last plan): recorded, and settings()
     *        gives them back for Project::add() on resume, so a later Skein whose 'speed' means something else continues with the same settings
     */
    public static function save(array $values, string $path, int $step, array $state = [], ?Rng $rng = null, ?Optimizer $optimizer = null, array $metadata = [], ?array $loader = null, ?array $policy = null): void
    {
        $host = fn(Tensor $t) => $t->to(CpuDevice::get());
        $tensors = [];
        foreach ($values as $n => $t) $tensors["param/$n"] = $host($t);
        foreach ($state as $n => $t) $tensors["state/$n"] = $host($t);
        $meta = ['format' => 'skein.checkpoint', 'step' => (string)$step] + $metadata;
        if ($rng) $meta += ['rng.seed' => (string)$rng->seed, 'rng.offset' => (string)$rng->offset];
        if ($loader !== null) $meta['loader'] = json_encode($loader, JSON_THROW_ON_ERROR);
        if ($policy !== null) $meta['policy'] = json_encode($policy, JSON_THROW_ON_ERROR);
        if ($optimizer) $meta += ['optimizer' => $optimizer::class, 'optimizer.config' => json_encode($optimizer->config(), JSON_THROW_ON_ERROR)];
        $tmp = "$path.tmp";
        \Skein\safetensors\save($tensors, $tmp, $meta);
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
            $copy = Buffer::fromString((new Contiguous($t))->compute()->buffer->toString())->view($t->dtype, $t->shape->toArray());   /* writable, not the mapped file */
            if (str_starts_with($n, 'param/')) $values[substr($n, 6)] = $copy;
            elseif (str_starts_with($n, 'state/')) $state[substr($n, 6)] = $copy;
        }
        return new self((int)$meta['step'], $values, $state, $meta);
    }

    /**
     * the recorded settings as Project::add()'s named arguments (prefer, matmulPrecision, deterministic, fusedKernels; empty: none was recorded):
     * resuming adds the training graph with them, so the resumed run uses exactly the same settings
     */
    public function settings(): array
    {
        if (!isset($this->metadata['policy'])) return [];
        $p = json_decode($this->metadata['policy'], true, 512, JSON_THROW_ON_ERROR);
        $r = [];
        foreach (['prefer' => 'prefer', 'matmul_precision' => 'matmulPrecision', 'deterministic' => 'deterministic', 'fused_kernels' => 'fusedKernels'] as $k => $arg)
            if (isset($p[$k])) $r[$arg] = $p[$k];
        return $r;
    }

    /** the data loader's position (null: none was saved): Loader::restore(), Prefetch::restore() */
    public function loader(): ?array
    {
        return isset($this->metadata['loader']) ? json_decode($this->metadata['loader'], true, 512, JSON_THROW_ON_ERROR) : null;
    }

    /** the Rng at the saved seed and offset (null: none was saved) */
    public function rng(): ?Rng
    {
        return isset($this->metadata['rng.seed']) ? new Rng((int)$this->metadata['rng.seed'], (int)$this->metadata['rng.offset']) : null;
    }
}
