<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{Buffer, DType};
use Skein\{Cast, Expression, Parameter, RandomNormal, RandomUniform};

/**
 * The random numbers of a training step: one seed and a counter offset, both Parameters of the graph ("rng.seed", "rng.offset": Int64 0-d, not
 * trained), so every step has new numbers on one compiled plan. Each call while the graph is built takes its own range of Philox counter blocks (at offset + the blocks
 * taken before it); advance() moves the offset past the blocks of one step. The state (seed, offset) is what a checkpoint keeps: the same seed and
 * offset give the same numbers on every backend.
 *
 * @property int $seed the Philox seed (written: also the graph's Parameter, once drawn)
 * @property int $offset the counter offset in blocks of 4 words (once drawn in a graph: its Parameter's value, which a training step moves past the
 *     step's numbers: its update; written: that value too)
 */
final class Rng
{
    /** the graph's seed and counter offset (Int64 0-d Parameters, not trained; made at the first draw) */
    private ?Parameter $seedParam = null, $offsetParam = null;
    /** the counter blocks the graph's calls take per step */
    public int $blocksPerStep = 0;
    /** $seed and $offset until the graph's Parameters exist (properties with side effects: __get and __set, as PHP 8.3 has no property hooks) */
    private int $seedValue = 0, $offsetValue = 0;

    public function __construct(int $seed = 0, int $offset = 0)
    {
        $this->seed = $seed;
        $this->offset = $offset;
    }

    public function __get(string $name): int
    {
        return match ($name) {
            'seed' => $this->seedValue,
            'offset' => $this->offsetParam !== null ? (int)$this->offsetParam->value->value : $this->offsetValue,
            default => throw new \Error('Undefined property: ' . self::class . '::$' . $name),
        };
    }

    public function __set(string $name, mixed $value): void
    {
        if ($name !== 'seed' && $name !== 'offset') throw new \Error('Cannot create dynamic property ' . self::class . '::$' . $name);
        if (!is_int($value)) throw new \TypeError('Cannot assign ' . get_debug_type($value) . ' to property ' . self::class . '::$' . $name . ' of type int');
        if ($name === 'seed') {
            $this->seedValue = $value;
            if ($this->seedParam !== null) $this->seedParam->value = self::i64($value);
        } else {
            $this->offsetValue = $value;
            if ($this->offsetParam !== null) $this->offsetParam->value = self::i64($value);
        }
    }

    public function __isset(string $name): bool
    {
        return $name === 'seed' || $name === 'offset';
    }

    /**
     * The library's generator: what a layer draws its starting weights from, and a Dropout its masks, when given no Rng of its own (seed 0 until
     * Skein\seed() sets one). One object for the process, so the layers made before a Skein\seed() see its new seed too.
     */
    public static function default(): self
    {
        static $rng = new self();
        return $rng;
    }

    private static function i64(int $v): \Buffers\Tensor
    {
        return Buffer::fromString(pack('q', $v))->view(DType::Int64, []);
    }

    private function base(int $blocks): Expression
    {
        $this->seedParam ??= new Parameter(self::i64($this->seed), 'rng.seed', false);
        $this->offsetParam ??= new Parameter(self::i64($this->offset), 'rng.offset', false);
        $at = $this->blocksPerStep;
        $this->blocksPerStep += $blocks;
        $this->offsetParam->update = $this->offsetParam + new Cast($this->blocksPerStep, DType::Int64);   /* (past every block taken: a training step's next) */
        return $this->offsetParam + new Cast($at, DType::Int64);
    }

    public function uniform(array $shape, float $lo = 0.0, float $hi = 1.0, DType $dtype = DType::Float32): Expression
    {
        $o = $this->base(\Skein\random_blocks($shape));
        return new RandomUniform($this->seedParam, $o, $shape, $lo, $hi, $dtype);
    }

    public function normal(array $shape, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32): Expression
    {
        $o = $this->base(\Skein\random_blocks($shape, 2));
        return new RandomNormal($this->seedParam, $o, $shape, $mean, $std, $dtype);
    }

    /** past the numbers of one step (what a Trainer's step does: the offset's update) */
    public function advance(): void
    {
        $this->offset += $this->blocksPerStep;
    }

    /** [seed, offset]: for a checkpoint */
    public function state(): array
    {
        return ['seed' => $this->seed, 'offset' => $this->offset];
    }
}
