<?php
namespace Skein\train;

use Buffers\Tensor;
use Skein\{Expression, Graph, Input};

/**
 * Any model the Trainer can train, given as its trainable values and a function: $forward(array $params, array $batch, bool $training): array, the
 * model's outputs (name => Expression) from its parameters and a batch, both as graph inputs (name => Input). A classifier
 * (examples/train_classifier.php):
 *
 *   [$v['l1.weight'], $v['l1.bias']] = Skein\nn\init\linear(2, 16, $rng);   // ... l2
 *   $model = new Model($v, fn($p, $b) => ['scores' => linear(tanh(linear($b['points'], $p['l1.weight'], $p['l1.bias'])), $p['l2.weight'], $p['l2.bias'])]);
 *
 * Training writes the new values into the tensors of $values. Two more things a model may have:
 * - $buffers: values it keeps that training does not differentiate (batch norm's running mean and variance). The function reads them in $params
 *   too; in training it returns their new values under the output 'buffers' (name => Expression), which the step writes into these tensors;
 * - $rng: the random numbers it draws (dropout, the noise of a VAE or of a diffusion step): new numbers each training step, the same ones for
 *   the same seed on every backend.
 * $training is true in a training step and false in run(): dropout off, batch norm with its running statistics.
 */
final class Model
{
    /** @var array<string, Input> the Inputs that stand for the values and the buffers in the graph */
    public readonly array $inputs;
    /** @var array<string, Graph> run()'s graphs, per batch shape and backend */
    private array $graphs = [];

    /**
     * @param array<string, Tensor> $values the trainable values by name (their initial values)
     * @param array<string, Tensor> $buffers the values the model updates without training them (their initial values)
     */
    public function __construct(public array $values, private \Closure $forward, public array $buffers = [], public readonly ?Rng $rng = null)
    {
        $in = [];
        foreach ($values + $buffers as $name => $v) $in[$name] = new Input($name, $v->dtype, $v->shape->toArray());
        if (count($in) !== count($values) + count($buffers)) throw new \ValueError('Model: a buffer has the name of a value');
        $this->inputs = $in;
    }

    /** the model's outputs for a batch of graph inputs (name => Input or Expression); in training, 'buffers' holds the buffers' new values */
    public function outputs(array $batch, bool $training = true): array
    {
        $out = ($this->forward)($this->inputs, $batch, $training);
        $new = $out['buffers'] ?? [];
        if (array_diff_key($new, $this->buffers)) throw new \ValueError('Model: the function returned buffers the model does not have: ' . implode(', ', array_keys(array_diff_key($new, $this->buffers))));
        return $out;
    }

    /**
     * The model's outputs for a batch of tensors, not training (dropout off, batch norm with its running statistics), on a backend (null: the
     * reference backend): name => Tensor. The graph is made once per batch shape and backend.
     */
    public function run(array $batch, ?string $backend = null, array $options = []): array
    {
        $key = json_encode([array_map(fn(Tensor $t) => [$t->dtype->name, $t->shape->toArray()], $batch), $backend, $options]);
        if (!isset($this->graphs[$key])) {
            $in = [];
            foreach ($batch as $k => $t) $in[$k] = new Input($k, $t->dtype, $t->shape->toArray());
            $out = $this->outputs($in, false);
            unset($out['buffers']);
            $this->graphs[$key] = (new Graph($out))->withBackend($backend ?? 'reference', $options);
        }
        $g = $this->graphs[$key];
        $all = $this->values + $this->buffers + $batch + ($this->rng?->inputs() ?? []);
        return array_combine(array_keys($g->outputs), $g->compute(array_intersect_key($all, $g->inputs)));
    }
}
