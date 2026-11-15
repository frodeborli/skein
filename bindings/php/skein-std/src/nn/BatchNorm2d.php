<?php
namespace Skein\nn;

use Buffers\{Buffer, DType};
use Skein\{Expression, Parameter};
use function Skein\{cast, where};

/**
 * torch.nn.BatchNorm2d built on $input [N, C, H, W]: normalised per channel; training (training()): with the batch's statistics, and the running ones
 * moved toward them; not training: with the running ones. Parameters weight, bias [C]; not trained (buffers): running_mean, running_var [C],
 * num_batches_tracked (the steps trained), each with its next value as its update (a Trainer writes them after each step). outputs(): [y, the new
 * running mean, the new running variance]
 */
final class BatchNorm2d extends Expression
{
    public Parameter $weight, $bias, $running_mean, $running_var, $num_batches_tracked;
    private array $results;

    public function __construct(int $channels, Expression $input, float $momentum = 0.1, float $eps = 1e-5, ?string $name = null)
    {
        $n = $name === null ? '' : "$name.";
        [$w, $b, $m, $v] = init\batch_norm_weights($channels);
        $this->weight = new Parameter("{$n}weight", $w);
        $this->bias = new Parameter("{$n}bias", $b);
        $this->running_mean = new Parameter("{$n}running_mean", $m, false);
        $this->running_var = new Parameter("{$n}running_var", $v, false);
        $this->num_batches_tracked = new Parameter("{$n}num_batches_tracked", Buffer::fromString(pack('q', 0))->view(DType::Int64, []), false);
        $this->results = batch_norm($input, $this->running_mean, $this->running_var, $this->weight, $this->bias, training(), $momentum, $eps);
        [, $this->running_mean->update, $this->running_var->update] = $this->results;
        $this->num_batches_tracked->update = where(training(), $this->num_batches_tracked + cast(1, DType::Int64), $this->num_batches_tracked);
        parent::__construct($this->results[0]);
    }

    public function outputs(): array
    {
        return [$this, $this->results[1], $this->results[2]];
    }
}
