<?php
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use function Skein\grad;

/**
 * AdamW (Loshchilov and Hutter; torch.optim.AdamW's definition, without amsgrad): the update as an ordinary graph of expressions, so it runs on any backend,
 * fused with the gradient computation into one training-step graph:
 *
 *   p <- p - lr * weight_decay * p;  m <- beta1 m + (1 - beta1) g;  v <- beta2 v + (1 - beta2) g^2;
 *   p <- p - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
 *
 * The moments are kept in the dtype of each parameter. The step number t and the hyperparameters are inputs ("adamw.step", "adamw.lr", "adamw.beta1",
 * "adamw.beta2", "adamw.eps", "adamw.weight_decay": Float32 and Float64 0-d) given by step() from this object's properties, so the graph and its compiled plan are
 * the same at every step: a learning-rate schedule sets $lr between steps.
 */
final class AdamW
{
    public function __construct(public float $lr = 1e-3, public float $beta1 = 0.9, public float $beta2 = 0.999,
        public float $eps = 1e-8, public float $weightDecay = 1e-2)
    {
    }

    /** @var array<string, Input> the hyperparameters' Inputs */
    private array $hyper = [];

    /** the Input of a hyperparameter: lr, beta1, beta2, eps, weight_decay */
    private function hyper(string $name): Input
    {
        return $this->hyper[$name] ??= new Input("adamw.$name", DType::Float64, []);   // (Float64: the scalar arithmetic as PyTorch's)
    }

    /** one update: [p', m', v'] for the parameter $p with the gradient $g and the moments $m, $v at step $t (1, 2, ...: a 0-d Float32); the hyperparameters are the Inputs "adamw.lr", ... */
    public function update(Tensor|Expression $p, Tensor|Expression $g, Tensor|Expression $m, Tensor|Expression $v, Tensor|Expression $t): array
    {
        return \Skein\adamw($p, $g, $m, $v, $t, $this->hyper('lr'), $this->hyper('beta1'), $this->hyper('beta2'), $this->hyper('eps'), $this->hyper('weight_decay'));   // (the named operation: a backend's optimizer kernel)
    }

    /** the values of the step's inputs: adamw.step and the hyperparameters, now */
    public function inputs(int $t): array
    {
        $f = fn(float $x) => Buffer::fromString(pack('e', $x))->view(DType::Float64, []);
        return ['adamw.step' => Buffer::fromString(pack('g', (float)$t))->view(DType::Float32, []), 'adamw.lr' => $f($this->lr), 'adamw.beta1' => $f($this->beta1), 'adamw.beta2' => $f($this->beta2),
            'adamw.eps' => $f($this->eps), 'adamw.weight_decay' => $f($this->weightDecay)];
    }

    /**
     * The graph of one training step: the loss, its gradient with respect to every parameter (Inputs: Parameters::$inputs) and the update. Inputs: the
     * loss's own (the parameters, the data), "m.<name>" and "v.<name>" for each parameter, "adamw.step". Outputs: "loss", then per parameter "<name>"
     * (the new value), "m.<name>", "v.<name>": bind them back for the next step (step() does).
     *
     * @param array<string, Input> $params
     */
    public function graph(Expression $loss, array $params): Graph
    {
        $t = new Input('adamw.step', DType::Float32, []);
        $grads = grad($loss, $params);
        $out = ['loss' => $loss];
        foreach ($params as $name => $p) {
            [$out[$name], $out["m.$name"], $out["v.$name"]] = $this->update($p, $grads[$name], new Input("m.$name", $p->dtype, $p->shape->toArray()), new Input("v.$name", $p->dtype, $p->shape->toArray()), $t);
        }
        return new Graph($out);
    }

    /** zeroed moments for the parameters' values: "m.<name>", "v.<name>" */
    public function state(array $values): array
    {
        $s = [];
        foreach ($values as $name => $v) {
            $shape = $v->shape->toArray();
            foreach (['m', 'v'] as $k) $s["$k.$name"] = (new Buffer(max(1, (int)array_product($shape)) * $v->dtype->byteSize()))->view($v->dtype, $shape);
        }
        return $s;
    }

    /**
     * Runs step $t (1, 2, ...) of $graph (graph()): writes the new parameters into the tensors of $values and the new moments into those of $state
     * (computeInto(): in place, so a backend may update them in their own memory: the pjrt backend donates the buffers when they are on its device; move
     * them there first, Tensor::to()), returns the loss (before the update). The tensors must be writable (Parameters::$values and state() are).
     *
     * @param array<string, Tensor> $values
     * @param array<string, Tensor> $state
     * @param array<string, Tensor> $data the other inputs of the loss
     */
    public function step(Graph $graph, array $values, array $state, int $t, array $data): float
    {
        $loss = (new Buffer($graph->outputs['loss']->dtype->byteSize()))->view($graph->outputs['loss']->dtype, []);
        $into = ['loss' => $loss];
        foreach ($values as $name => $v) {
            $into[$name] = $v;
            $into["m.$name"] = $state["m.$name"];
            $into["v.$name"] = $state["v.$name"];
        }
        $graph->computeInto($into, $values + $state + $data + $this->inputs($t));
        return (float)$loss->value;
    }
}
