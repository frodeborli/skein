<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/**
 * torch.nn.Dropout on $input (an Expression of known shape, or a Tensor): in training each value kept with probability 1 - p and scaled by
 * 1 / (1 - p), the mask from $rng (default the library's: Skein\seed()); not training: the input. Training is the Input named 'training'
 * (Bool, 0-d) that every such layer shares: a Trainer's steps fill it with true; compute() is given it (['training' => false]).
 */
final class Dropout extends Expression
{
    /** where its masks come from */
    public readonly Rng $rng;

    public function __construct(public readonly float $p, Expression|Tensor $input, ?Rng $rng = null)
    {
        $this->rng = $rng ?? Rng::default();
        /* (built on its input: a stage would have two holes, the input's and 'training') */
        parent::__construct(\Skein\where(internal\training(), dropout($input, $p, $this->rng), $input));
    }
}
