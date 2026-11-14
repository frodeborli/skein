<?php
namespace Skein\train;

use Buffers\Tensor;
use Skein\{Expression, Input};

/**
 * Any model the Trainer can train, given as its trainable values and a function: $forward(array $params, array $batch): array, the model's outputs
 * (name => Expression) from its parameters and a batch, both as graph inputs (name => Input). A classifier (examples/train_classifier.php):
 *
 *   [$v['l1.weight'], $v['l1.bias']] = Skein\nn\init\linear(2, 16, $rng);   // ... l2
 *   $model = new Model($v, fn($p, $b) => ['scores' => linear(tanh(linear($b['points'], $p['l1.weight'], $p['l1.bias'])), $p['l2.weight'], $p['l2.bias'])]);
 *
 * Training writes the new values into the tensors of $values.
 */
final class Model
{
    /** @var array<string, Input> the Inputs that stand for the values in the graph */
    public readonly array $inputs;

    /** @param array<string, Tensor> $values the trainable values by name (their initial values) */
    public function __construct(public array $values, private \Closure $forward)
    {
        $in = [];
        foreach ($values as $name => $v) $in[$name] = new Input($name, $v->dtype, $v->shape->toArray());
        $this->inputs = $in;
    }

    /** the model's outputs for a batch of graph inputs (name => Input or Expression) */
    public function outputs(array $batch): array
    {
        return ($this->forward)($this->inputs, $batch);
    }
}
