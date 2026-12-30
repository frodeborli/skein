<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{All, Cast, Expression, Graph, Input, IsFinite, LogicalAnd, Minimum, Sqrt, Sum, Where};
use function Skein\grad;

/**
 * An optimizer as part of a training-step graph: the update of every parameter written with Skein's operations (or a named operation: adamw), the
 * step number and every hyperparameter Inputs of the graph ("<prefix>.step", "<prefix>.lr", ...: Float32 and Float64 0-d), set from this object's
 * properties at each run, so a schedule changes them without a new plan. Optional: gradient clipping by the global norm ($clipNorm:
 * torch.nn.utils.clip_grad_norm_'s, the coefficient max_norm / (norm + 1e-6) clamped to 1), and gradient accumulation over micro-batches
 * (gradients(), apply(), stepAccumulated()).
 *
 * The state of a parameter <name>: "<slot>.<name>" for each of slots() (zeros at first: state()).
 */
abstract class Optimizer
{
    /** the project step() and stepAccumulated() run their graphs in (where and how: Project::add() settings); null: the default */
    public ?\Skein\Project $project = null;


    /** global-norm gradient clipping (null: none; every optimizer's constructor takes it as clipNorm:); the value is an input too ("<prefix>.max_norm") */
    public ?float $clipNorm = null;

    /** dynamic loss scaling for Float16 training (null: none): graph() scales the loss and skips a step whose gradients overflow (LossScaler) */
    public ?LossScaler $lossScaler = null;

    /** @var array<string, Input> */
    private array $hyperInputs = [];

    /** @var array<string, Input> the state's Inputs of the last graph made ("<slot>.<name>") */
    private array $stateInputs = [];

    /** the name the inputs have: "<prefix>.lr" */
    abstract protected function prefix(): string;

    /** @return list<string> the state of a parameter */
    abstract protected function slots(): array;

    /** the shape of a slot of the state of a parameter of $shape (null: that parameter has none) */
    protected function slotShape(string $slot, array $shape): ?array
    {
        return $shape;
    }

    /** @return array<string, float> the hyperparameters now */
    abstract protected function hyperparameters(): array;

    /**
     * @return array<string, float> values computed from the hyperparameters on the host, in double precision as PyTorch's Python floats are
     * ("one_minus_beta1" ...): inputs like the hyperparameters. The update reads them with h() and only casts them, so no backend has to do
     * Float64 arithmetic (ggml holds no Float64 values: it refused SGD's 1 - dampening)
     */
    protected function derived(): array
    {
        return [];
    }

    /**
     * one parameter's update: ['p' => p', slot => slot' ...] from p, its gradient g, its state (slot => value) and the step t (Float32 0-d, from 1)
     *
     * @param array<string, Tensor|Expression> $s
     */
    abstract protected function update(Tensor|Expression $p, Tensor|Expression $g, array $s, Tensor|Expression $t): array;

    /** an optimizer of class $class with the hyperparameters config() gave (a checkpoint's metadata: Trainer::resume()) */
    public static function fromConfig(string $class, array $config): self
    {
        if (!is_subclass_of($class, self::class)) throw new \ValueError("$class is not an optimizer");
        $args = [];
        foreach ((new \ReflectionMethod($class, '__construct'))->getParameters() as $p) {
            $key = strtolower(preg_replace('/([A-Z])/', '_$1', $p->getName()));   /* (weightDecay: weight_decay, as config() names it) */
            if (array_key_exists($key, $config)) $args[$p->getName()] = $config[$key];
        }
        return new $class(...$args);
    }

    /** the hyperparameters and the clipping norm now (a checkpoint's metadata) */
    public function config(): array
    {
        return $this->hyperparameters() + ['clip_norm' => $this->clipNorm];
    }

    /** the Input of hyperparameter $name (Float64 0-d: the scalar arithmetic as PyTorch's Python floats) */
    protected function h(string $name): Input
    {
        return $this->hyperInputs[$name] ??= new Input($this->prefix() . ".$name", DType::Float64, []);
    }

    /** a hyperparameter in the dtype of $like (its arithmetic done in Float64 before: pass an Expression of h()) */
    protected static function as(Tensor|Expression $x, Tensor|Expression $like): Expression
    {
        return new Cast($x, $like->dtype);
    }

    /** the values of the step's inputs now: the step $t, the hyperparameters, the clipping norm */
    public function inputs(int $t, int $accumulated = 1): array
    {
        $f = fn(float $x) => Buffer::fromString(pack('e', $x))->view(DType::Float64, []);
        $in = [$this->prefix() . '.step' => Buffer::fromString(pack('g', (float)$t))->view(DType::Float32, []), $this->prefix() . '.accumulated' => $f((float)$accumulated)];
        foreach ($this->hyperparameters() + $this->derived() as $k => $v) $in[$this->prefix() . ".$k"] = $f($v);
        $in[$this->prefix() . '.max_norm'] = $f($this->clipNorm ?? INF);
        if ($this->lossScaler) $in[$this->prefix() . '.loss_scale'] = $f($this->lossScaler->scale);
        return $in;
    }

    /**
     * the updates of $params from their gradients $grads: outputs per parameter "<name>" and "<slot>.<name>"
     *
     * @param array<string, Input> $params
     * @param array<string, Expression> $grads
     */
    protected function updates(array $params, array $grads): array
    {
        $t = new Input($this->prefix() . '.step', DType::Float32, []);
        if ($this->clipNorm !== null) {   /* clip_grad_norm_: the 2-norm of all the gradients (Float32 for narrower dtypes), coef = min(1, max_norm / (norm + 1e-6)) */
            $acc = DType::Float32;
            foreach ($grads as $g) if ($g->dtype === DType::Float64) $acc = DType::Float64;
            $sq = null;
            /* (compiler 4) the squares summed over every gradient, one square root: torch's norm of the per-tensor norms (foreach_norm) is the
             * same number. A norm of each, squared again, was two more operations a gradient (153 square roots and products in the chess step) */
            foreach ($grads as $g) { $w = new Cast($g, $g->dtype === DType::Float64 ? DType::Float64 : DType::Float32); $s = new Cast(new Sum($w * $w), $acc); $sq = $sq === null ? $s : $sq + $s; }
            $coef = new Minimum(new Cast($this->h('max_norm'), $acc) / (new Sqrt($sq) + 1e-6), 1.0);
            foreach ($grads as $n => $g) $grads[$n] = $g * new Cast($coef, $g->dtype);
        }
        $out = [];
        foreach ($params as $name => $p) {
            $s = [];
            foreach ($this->slots() as $k) if (($sh = $this->slotShape($k, $p->shape->toArray())) !== null) $s[$k] = $this->stateInputs["$k.$name"] = new Input("$k.$name", $p->dtype, $sh);
            $r = $this->update($p, $grads[$name], $s, $t);
            $out[$name] = $r['p'];
            foreach ($s as $k => $_) $out["$k.$name"] = $r[$k];
        }
        return $out;
    }

    /**
     * The graph of one training step: "loss", then per parameter its new value "<name>" and state "<slot>.<name>" (bind them back: step()), and
     * the outputs $also (name => Expression: what the step computes besides, such as a model's buffers).
     *
     * @param array<string, Input> $params
     */
    public function graph(Expression $loss, array $params, array $also = []): Graph
    {
        if (!$this->lossScaler) return (new Graph(['loss' => $loss] + $this->updates($params, grad($loss, $params)) + $also));
        /* loss scaling: the gradients of loss * scale (in Float32), divided by the scale; a step with a gradient that is not finite keeps every
         * parameter and state as it was, and says so in "finite" */
        $scale = new Cast($this->h('loss_scale'), DType::Float32);
        $grads = grad(new Cast($loss, DType::Float32) * $scale, $params);
        $finite = null;
        foreach ($grads as $n => $g) {
            $grads[$n] = new Cast(new Cast($g, DType::Float32) / $scale, $g->dtype);
            $ok = new All(new IsFinite($g));
            $finite = $finite === null ? $ok : new LogicalAnd($finite, $ok);
        }
        $out = [];
        foreach ($this->updates($params, $grads) as $k => $v) {
            $old = $params[$k] ?? $this->stateInputs[$k];   /* (a state: the Input updates() read) */
            $out[$k] = new Where($finite, $v, $old);
        }
        return (new Graph(['loss' => $loss, 'finite' => new Cast($finite, DType::Float32)] + $out + $also));
    }

    /**
     * Gradient accumulation, the first graph: "loss" and "grad.<name>" = its input "grad.<name>" + this micro-batch's gradient (run it into the
     * accumulators: stepAccumulated()).
     */
    public function gradients(Expression $loss, array $params): Graph
    {
        $out = ['loss' => $loss];
        foreach (grad($loss, $params) as $name => $g) $out["grad.$name"] = new Input("grad.$name", $g->dtype, $g->shape->toArray()) + $g;
        return (new Graph($out));
    }

    /** Gradient accumulation, the second graph: the update from the accumulated gradients divided by their count ("<prefix>.accumulated") */
    public function apply(array $params): Graph
    {
        $n = $this->h('accumulated');
        $grads = [];
        foreach ($params as $name => $p) $grads[$name] = new Input("grad.$name", $p->dtype, $p->shape->toArray()) / new Cast($n, $p->dtype);
        return (new Graph($this->updates($params, $grads)));
    }

    /** zeros for the state of the parameters' values, each in the memory of its value (a device's: the steps update it there, never moved) */
    public function state(array $values): array
    {
        $s = [];
        foreach ($values as $name => $v) foreach ($this->slots() as $k) if (($sh = $this->slotShape($k, $v->shape->toArray())) !== null) $s["$k.$name"] = self::zeros($v, $sh);
        return $s;
    }

    protected static function zeros(Tensor $like, ?array $shape = null): Tensor
    {
        $shape ??= $like->shape->toArray();
        $z = (new Buffer(max(1, (int)array_product($shape)) * $like->dtype->byteSize()))->view($like->dtype, $shape);
        /* (widen round 5) where the value is: a state in host memory went to the device and back with every step (SmolLM2-135M at 256 tokens:
         * 0.72 s a step, 0.49 s with its moments on the card) */
        return $like->buffer->device->hostAccessible ? $z : $z->to($like->buffer->device);
    }

    /**
     * Where step() writes the results of $graph (graph()): output name => Tensor: the new parameters into the tensors of $values, the new state
     * into those of $state, $also's outputs into its tensors, the loss (and 'finite') into new ones. Project::placement()'s $into: the plan of
     * the step as it runs, its new values counted in the memory of the old (widen round 15)
     */
    public function destinations(Graph $graph, array $values, array $state, array $also = []): array
    {
        $loss = $this->spareLoss;   /* (the tensor of a loss that was read: the next step's is written there, as a device allocation costs more than the step's host work) */
        $this->spareLoss = null;
        if (!$loss) {
            $loss = (new Buffer($graph->outputs['loss']->dtype->byteSize()))->view($graph->outputs['loss']->dtype, []);
            /* a step on one device writes its loss there: a run whose results all stay on the device returns once queued (Skein\defer_runs()); a loss in
             * host memory makes every step wait for it (Trainer sets lossDevice when its model runs on one device) */
            if ($this->lossDevice) $loss = $loss->to($this->lossDevice);
        }
        /* (the parameters' and the state's destinations are the same tensors every step: made again only when the sets are not the same ones) */
        if ($this->destCache === null || $this->destCache[0] !== $values || $this->destCache[1] !== $state) {
            $params = [];
            foreach ($values as $name => $v) {
                $params[$name] = $v;
                foreach ($this->slots() as $k) if (isset($state["$k.$name"])) $params["$k.$name"] = $state["$k.$name"];
            }
            $this->destCache = [$values, $state, $params];
        }
        $into = array_replace(['loss' => $loss] + $also, $this->destCache[2]);
        if (isset($graph->outputs['finite'])) $into['finite'] = (new Buffer(4))->view(DType::Float32, []);
        return $into;
    }

    /** where the loss of a step is written (null: host memory; the step then waits for it) */
    public ?\Buffers\Device $lossDevice = null;
    private ?\Buffers\Tensor $spareLoss = null;
    /** @var array{0: array, 1: array, 2: array}|null the $values and $state destinations() last made its parameter destinations from, and those */
    private ?array $destCache = null;

    /**
     * Runs step $t (1, 2, ...) of $graph (graph()): writes the new parameters into the tensors of $values and the new state into those of $state
     * (computeInto: in place, so a backend may update them in their own memory), and the outputs $also of graph() into the tensors of $also (name
     * => Tensor); $inputs: inputs($t), when the caller has them already; returns the loss (before the update) as a lazy Loss: the step is queued on the device (Skein\defer_runs()) and returns, Loss::$value waits for it.
     */
    public function step(Graph $graph, array $values, array $state, int $t, array $data, array $also = [], ?array $inputs = null): Loss
    {
        $into = $this->destinations($graph, $values, $state, $also);
        $loss = $into['loss'];
        $finite = $into['finite'] ?? null;
        $was = \Skein\defer_runs(true);
        try {
            ($this->project ?? \Skein\Project::default())->computeInto($graph, $into, array_intersect_key($values + $state + $data + ($inputs ?? $this->inputs($t)), $graph->inputs));   /* (Parameters bind themselves: not inputs) */
        } finally { \Skein\defer_runs($was); }
        if ($finite && $this->lossScaler) $this->lossScaler->update($finite->value > 0);
        return new Loss($loss, function ($t) { $this->spareLoss = $t; });
    }

    /**
     * Step $t with gradient accumulation: the gradients of every micro-batch ($batches: a list of data arrays) added up (gradients()), then the update
     * of their mean (apply()). Returns the mean of the micro-batches' losses.
     */
    public function stepAccumulated(Graph $gradients, Graph $apply, array $values, array $state, int $t, array $batches): float
    {
        if ($this->lossScaler) throw new \LogicException('Gradient accumulation with loss scaling is not supported: train in BFloat16 or Float32, or without accumulation');
        $acc = [];
        foreach ($values as $name => $v) $acc["grad.$name"] = self::zeros($v);
        $l = 0.0;
        foreach ($batches as $data) {
            $loss = (new Buffer(8))->view($gradients->outputs['loss']->dtype, []);
            ($this->project ?? \Skein\Project::default())->computeInto($gradients, ['loss' => $loss] + $acc, array_intersect_key($values + $acc + $data, $gradients->inputs));
            $l += (float)$loss->value;
        }
        $into = [];
        foreach ($values as $name => $v) {
            $into[$name] = $v;
            foreach ($this->slots() as $k) if (isset($state["$k.$name"])) $into["$k.$name"] = $state["$k.$name"];
        }
        ($this->project ?? \Skein\Project::default())->computeInto($apply, $into, array_intersect_key($values + $state + $acc + $this->inputs($t, count($batches)), $apply->inputs));
        return $l / count($batches);
    }
}
