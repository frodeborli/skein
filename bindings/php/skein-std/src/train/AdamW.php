<?php
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use function Skein\{cast, grad, pow, sqrt};

/**
 * AdamW (Loshchilov and Hutter; torch.optim.AdamW's definition, without amsgrad): the update as an ordinary graph of expressions, so it runs on any backend,
 * fused with the gradient computation into one training-step graph:
 *
 *   p <- p - lr * weight_decay * p;  m <- beta1 m + (1 - beta1) g;  v <- beta2 v + (1 - beta2) g^2;
 *   p <- p - lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + eps)
 *
 * The moments are kept in the dtype of each parameter. The step number t is an input ("adamw.step", Float32 0-d), so the graph is the same at every step.
 */
final class AdamW
{
    public function __construct(public readonly float $lr = 1e-3, public readonly float $beta1 = 0.9, public readonly float $beta2 = 0.999,
        public readonly float $eps = 1e-8, public readonly float $weightDecay = 1e-2)
    {
    }

    /** one update: [p', m', v'] for the parameter $p with the gradient $g and the moments $m, $v at step $t (1, 2, ...: a 0-d Float32) */
    public function update(Tensor|Expression $p, Tensor|Expression $g, Tensor|Expression $m, Tensor|Expression $v, Tensor|Expression $t): array
    {
        $dt = $p->dtype;
        $t = cast($t, $dt);
        $m2 = $m * $this->beta1 + $g * (1 - $this->beta1);
        $v2 = $v * $this->beta2 + $g * $g * (1 - $this->beta2);
        $c1 = 1.0 - pow($this->beta1, $t);
        $c2 = 1.0 - pow($this->beta2, $t);
        $p2 = $p * (1 - $this->lr * $this->weightDecay) - ($m2 / $c1) / (sqrt($v2 / $c2) + $this->eps) * $this->lr;
        return [$p2, $m2, $v2];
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
     * Runs step $t (1, 2, ...) of $graph (graph()): updates $values (the parameters) and $state (the moments) with its outputs, returns the loss (before the update).
     *
     * @param array<string, Tensor> $values
     * @param array<string, Tensor> $state
     * @param array<string, Tensor> $data the other inputs of the loss
     */
    public function step(Graph $graph, array &$values, array &$state, int $t, array $data): float
    {
        $r = $graph->compute($values + $state + $data + ['adamw.step' => Buffer::fromString(pack('g', (float)$t))->view(DType::Float32, [])]);
        $r = array_combine(array_keys($graph->outputs), $r);
        foreach ($values as $name => $_) {
            $values[$name] = $r[$name];
            $state["m.$name"] = $r["m.$name"];
            $state["v.$name"] = $r["v.$name"];
        }
        $loss = $r['loss'];
        return (float)($loss->buffer->device->hostAccessible ? $loss : $loss->to(\Buffers\CpuDevice::get()))->value;
    }
}
