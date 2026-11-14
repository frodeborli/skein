<?php
namespace Skein\train;

use Buffers\{Buffer, DType};
use Skein\{Expression, Input};

/**
 * The random numbers of a training step: one seed and a counter offset, both Inputs of the graph ("rng.seed", "rng.offset": Int64 0-d), so every
 * step has new numbers on one compiled plan. Each call while the graph is built takes its own range of Philox counter blocks (at offset + the blocks
 * taken before it); advance() moves the offset past the blocks of one step. The state (seed, offset) is what a checkpoint keeps: the same seed and
 * offset give the same numbers on every backend.
 */
final class Rng
{
    private ?Input $seedIn = null, $offsetIn = null;
    /** the counter blocks the graph's calls take per step */
    public int $blocksPerStep = 0;

    public function __construct(public int $seed = 0, public int $offset = 0)
    {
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

    private function base(int $blocks): Expression
    {
        $this->seedIn ??= new Input('rng.seed', DType::Int64, []);
        $this->offsetIn ??= new Input('rng.offset', DType::Int64, []);
        $at = $this->blocksPerStep;
        $this->blocksPerStep += $blocks;
        return $this->offsetIn + \Skein\cast($at, DType::Int64);
    }

    public function uniform(array $shape, float $lo = 0.0, float $hi = 1.0, DType $dtype = DType::Float32): Expression
    {
        $o = $this->base(\Skein\random_blocks($shape));
        return \Skein\random_uniform($this->seedIn, $o, $shape, $lo, $hi, $dtype);
    }

    public function normal(array $shape, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32): Expression
    {
        $o = $this->base(\Skein\random_blocks($shape, 2));
        return \Skein\random_normal($this->seedIn, $o, $shape, $mean, $std, $dtype);
    }

    /** the inputs of a run: rng.seed, rng.offset */
    public function inputs(): array
    {
        $i = fn(int $v) => Buffer::fromString(pack('q', $v))->view(DType::Int64, []);
        return $this->seedIn !== null ? ['rng.seed' => $i($this->seed), 'rng.offset' => $i($this->offset)] : [];
    }

    /** past the numbers of one step */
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
