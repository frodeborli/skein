<?php
namespace Skein\nn;

use Buffers\{Buffer, DType};
use Skein\{Expression, Parameter};
use function Skein\{cast, where};

/**
 * torch.nn.BatchNorm2d built on $input [N, C, H, W]: normalised per channel; training (the Input 'training' every such layer shares: Dropout's doc): with the batch's statistics, and the running ones
 * moved toward them; not training: with the running ones. Parameters weight, bias [C]; not trained (buffers): running_mean, running_var [C],
 * num_batches_tracked (the steps trained), each with its next value as its update (a Trainer writes them after each step). outputs(): [y, the new
 * running mean, the new running variance]
 */
final class BatchNorm2d extends Expression   /* (several results: built on its input, the first result as its start) */
{
    public readonly Parameter $weight, $bias, $running_mean, $running_var, $num_batches_tracked;
    private array $results;

    public function __construct(int $channels, Expression $input, float $momentum = 0.1, float $eps = 1e-5, ?string $name = null)
    {
        $n = fn(string $p) => $name === null ? null : "$name.$p";
        [$w, $b, $m, $v] = init\batch_norm_weights($channels);
        $this->weight = new Parameter($w, $n('weight'));
        $this->bias = new Parameter($b, $n('bias'));
        $this->running_mean = new Parameter($m, $n('running_mean'), false);
        $this->running_var = new Parameter($v, $n('running_var'), false);
        $this->num_batches_tracked = new Parameter(Buffer::fromString(pack('q', 0))->view(DType::Int64, []), $n('num_batches_tracked'), false);
        $this->results = batch_norm($input, $this->running_mean, $this->running_var, $this->weight, $this->bias, internal\training(), $momentum, $eps);
        [, $this->running_mean->update, $this->running_var->update] = $this->results;
        $this->num_batches_tracked->update = where(internal\training(), $this->num_batches_tracked + cast(1, DType::Int64), $this->num_batches_tracked);
        parent::__construct($this->results[0]);
    }

    public function outputs(): array
    {
        return [$this, $this->results[1], $this->results[2]];
    }
}
