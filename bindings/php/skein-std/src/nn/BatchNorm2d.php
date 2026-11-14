<?php
namespace Skein\nn;

use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;

/**
 * torch.nn.BatchNorm2d: x [N, C, H, W] normalised per channel; training: with the batch's statistics, and the running ones moved toward them;
 * not training: with the running ones. Weights weight, bias [C]; buffers running_mean, running_var [C], num_batches_tracked (the steps trained)
 */
final class BatchNorm2d extends Module
{
    public Tensor|Expression $weight, $bias, $running_mean, $running_var, $num_batches_tracked;

    public function __construct(int $channels, public readonly float $momentum = 0.1, public readonly float $eps = 1e-5)
    {
        [$this->weight, $this->bias, $this->running_mean, $this->running_var] = init\batch_norm($channels);
        $this->num_batches_tracked = Buffer::fromString(pack('q', 0))->view(DType::Int64, []);
    }

    protected function bufferNames(): array
    {
        return ['running_mean', 'running_var', 'num_batches_tracked'];
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        [$y, $mean, $var] = batch_norm($x, $this->running_mean, $this->running_var, $this->weight, $this->bias, $this->training, $this->momentum, $this->eps);
        if ($this->training) {
            $this->updated('running_mean', $mean);
            $this->updated('running_var', $var);
            $this->updated('num_batches_tracked', $this->num_batches_tracked + \Skein\cast(1, DType::Int64));
        }
        return $y;
    }
}
