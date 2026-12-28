<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input, Parameter};
use Skein\models\CausalLM;

/**
 * Trains a model: one call of step() per batch. The model is an Expression (layers built on each other: docs/glossary.md), a Graph of several
 * outputs, or a language model (CausalLM). The Trainer finds the model's Parameters by walking it (Skein\nn\parameters()) and updates the
 * trainable ones; the loss is any function of the model's output and the batch.
 *
 *   $h = new Linear(8, 16);                    // hole 'x' [any, 8]
 *   $y = new Linear(16, 4, relu($h));
 *   $train = new Trainer($y, loss: fn($out, $batch) => mse_loss($out, $batch['y']), optimizer: new AdamW(lr: 0.01));
 *   foreach ($batches as $batch) $loss = $train->step($batch);   // $batch: ['x' => Tensor, 'y' => Tensor]
 *   $y->compute(['x' => $data]);              // the trained Parameters (not training: dropout off, batch norm on its running statistics)
 *   $train->save('ckpt/');
 *   $train = Trainer::resume('ckpt/', loss: ..., model: $y);
 *
 * A batch fills the model's holes by name ('x'; a hole without declared dtype or shape takes the batch's); its other entries are Inputs of the
 * loss ($batch['y']). In a step the Input 'training' that dropout and batch norm share is true (dropout on, batch norm with the batch's
 * statistics); compute() afterwards is given it as false. The Parameters that are not trained but have an update
 * (batch norm's running statistics, an Rng's counter) get their next values. A CausalLM (Skein\models\load($dir)) reads the batch's 'tokens' and
 * gives 'logits'; Skein\text\next_token_batch() makes such batches.
 *
 * What it decides, each overridable by a named argument of the constructor:
 * - where it runs ($devices): every device of the ggml plugin (GPUs and the CPU), placed by the planner; else the reference backend;
 * - the dtype a CausalLM computes in ($precision): training_precision() of the fastest device (BFloat16, Float16, or Float32); the weights are
 *   kept and updated in Float32 when it is narrower (master weights). An Expression computes in the dtypes of its Parameters;
 * - the matmul precision of a Float32 step ($settings['matmulPrecision']): 'medium', BFloat16 autocast (BFloat16 operands, Float32 sums; the
 *   weights and the optimizer in Float32); a matmulPrecision of the settings or the project instead, or what a prefer of either means
 *   (docs/design/project.md "What prefer means": 'balance' 'high', 'accuracy' 'highest', Float32 products as torch's default);
 * - loss scaling ($lossScaling): a LossScaler when the model computes in Float16, none otherwise;
 * - activation checkpointing ($checkpointLayers: each layer keeps only its input for the backward pass and computes its other values again there):
 *   on when the step does not fit the devices without it, or fits fewer of them with it (for a CausalLM that has it); placement()'s 'explain'
 *   says what was chosen, why, and what it costs;
 * - the optimizer's state (zeros at first), the step count (the schedule's position and Adam's bias correction), the training graph (made at the
 *   first step of each batch shape).
 *
 * The parts underneath are usable on their own: examples/train_explained.php builds the same training step by hand.
 */
final class Trainer
{
    /** the model being trained: the Expression or Graph given, or the trainable copy of a CausalLM (CausalLM::trainable(): its parameters() are the weights) */
    public readonly CausalLM|Expression|Graph $model;
    /** @var array<string, Parameter> an Expression's or a Graph's trainable Parameters, by name (Skein\nn\parameters()) */
    public readonly array $parameters;
    /** @var array<string, Parameter> its Parameters that are not trained (batch norm's running statistics, an Rng's counter), by name: a step writes their updates */
    public readonly array $buffers;
    /** steps done so far */
    public int $steps = 0;
    /** the dtype a CausalLM computes in (an Expression: Float32 unless given; its Parameters decide) */
    public readonly DType $precision;
    /** how $precision was chosen, a line of placement()'s 'explain': given, measured on a device (and its products' speeds) or taken from the cache of an earlier measurement, recorded in a checkpoint */
    private string $precisionWhy;
    public readonly ?LossScaler $lossScaler;
    /** the loss of the last step */
    public ?float $lastLoss = null;

    /** @var array<string, Tensor> the optimizer's state ("<slot>.<name>") */
    private array $state;
    /** @var array<string, Graph> the training graph per batch shape */
    private array $graphs = [];
    private string $backend;
    private array $options;
    /** the runtime of the steps */
    public readonly \Skein\Project $project;
    /** the inputs of the last step (placement() plans for them) */
    private array $lastInputs = [];
    /** @var array<int, true> the graphs (by object id) whose optimizer state was put where their plan reads it: settle() */
    private array $settled = [];
    /** per batch shape: why activation checkpointing is on or off (a line of placement()'s 'explain'), when it was decided by the plan */
    private array $checkpointWhy = [];

    /**
     * @param \Closure $loss fn($out, array $batch): Expression, the loss to make smaller: $out the model's output (an Expression's: itself; a Graph's:
     *        its outputs by name; a CausalLM's: ['logits' => [T, vocab] or [B, T, vocab]]), $batch the batch's entries as Expressions under the keys
     *        step() gets (the model's own holes where they name one)
     * @param ?DType $precision the dtype a CausalLM computes in (null: measured, training_precision())
     * @param LossScaler|bool|null $lossScaling a scaler, false for none, null: one when the model computes in Float16
     * @param ?array $devices the devices to train on, as placement targets ("ggml:ggml-cuda:0", ...), or a map of them to memory caps
     *        (["ggml:ggml-cuda:0" => '6G', ...]: the plan uses at most that much there) (null: all of the ggml plugin's)
     * @param ?string $backend one backend for the whole step instead of a placement ('reference', 'ggml', 'pjrt'), with $options
     * @param ?bool $checkpointLayers activation checkpointing (CausalLM::$checkpointLayers) on or off; null: on when the step does not fit the
     *        devices without it or fits fewer devices with it (with a placement over devices; one backend: off)
     * @param ?\Skein\Project $project the runtime of the training steps (null: the default project)
     * @param array $settings the training graph's settings in the project: Project::add()'s named arguments (prefer, matmulPrecision,
     *        deterministic, fusedKernels ...); resume() gives the checkpoint's
     */
    public function __construct(CausalLM|Expression|Graph $model, private \Closure $loss, public readonly Optimizer $optimizer = new AdamW(), public readonly ?Schedule $schedule = null,
        ?DType $precision = null, LossScaler|bool|null $lossScaling = null, ?array $devices = null, ?string $backend = null, array $options = [],
        public readonly ?bool $checkpointLayers = null, ?\Skein\Project $project = null, private array $settings = [])
    {
        $this->project = $project ?? \Skein\Project::default();
        $this->optimizer->project = $this->project;
        [$this->backend, $this->options, $measure] = self::target($devices, $backend, $options);
        if ($precision !== null) [$this->precision, $this->precisionWhy] = [$precision, "Training precision: {$precision->name} (given)."];
        elseif ($measure && $model instanceof CausalLM) [$this->precision, $this->precisionWhy] = self::measuredPrecision($measure, $settings['prefer'] ?? $this->project->settings()['prefer']['value'] ?? 'speed');
        else [$this->precision, $this->precisionWhy] = [DType::Float32, 'Training precision: Float32' . ($model instanceof CausalLM ? ' (the reference backend).' : ' (an Expression: its Parameters decide).')];
        /* (widen round 6) Float32 training keeps Float32 products: at the default matmul precision ('medium') a device may compute a large product
         * of activations in BFloat16 (ggml-cuda: cuBLAS's BFloat16 product, as autocast's), which took SmolLM2's 13-step Float32 loss from
         * 11.807 (torch's Float32: 11.806) to 12.365. A project's or add()'s own matmulPrecision stays. (widen round 13) An Expression too: its
         * convolutions and products in BFloat16 (autocast) only when asked, matmulPrecision 'medium' in the settings or the project, or prefer
         * 'speed' set on the project or in the settings; accurate by default. (widen round 14, Frode's decision) BF16 autocast is the default: a
         * Float32 step computes at 'medium' (BFloat16 operands where a device has fast BFloat16 products, Float32 sums; the weights and the
         * optimizer in Float32; a device without them keeps Float32, its 'medium' being Float32's). 'high' is the opt-out: settings
         * matmulPrecision 'high', a project's matmul precision, or a prefer set (bl-num: it was mapped to 'high' here, so prefer 'accuracy' trained
         * with TF32 products where its table says 'highest': the families' MLP on the RTX PRO 6000 was 0.013 from torch; now the project's
         * policy resolves it) */
        $prefer = $this->settings['prefer'] ?? (($this->project->settings()['prefer'] ?? null)['value'] ?? null);
        if ($this->precision === DType::Float32 && !isset($this->settings['matmulPrecision']) && !isset($this->project->settings()['matmul_precision']) && ($prefer === null || $prefer === 'speed' || $prefer === 'default'))
            $this->settings['matmulPrecision'] = 'medium';
        $this->lossScaler = $lossScaling instanceof LossScaler ? $lossScaling : ($lossScaling === false || ($lossScaling === null && $this->precision !== DType::Float16) ? null : new LossScaler());
        $this->optimizer->lossScaler = $this->lossScaler;
        if ($model instanceof CausalLM) {
            $this->parameters = $this->buffers = [];
        } else {
            $all = \Skein\nn\parameters($model);
            $this->parameters = array_filter($all, fn(Parameter $p) => $p->trainable);
            $this->buffers = array_filter($all, fn(Parameter $p) => !$p->trainable);
            if (!$this->parameters) throw new \ValueError('Trainer: the model has no trainable Parameters');
            if ($lost = self::onlyThroughCallbacks($model, $this->parameters))
                trigger_error('Trainer: the Parameters ' . implode(', ', $lost) . ' reach the model\'s output only through a callback: gradients stop there, so they would never learn (build that part as a stage of the chain, $this->f() instead of $this->f(...))', E_USER_WARNING);
        }
        /* (widen round 5) a step on one device keeps the Parameters there: in host memory they went to the device and back with every step
         * (the optimizer's state follows its value: Optimizer::state(); over several devices it then goes where the plan reads it, at the
         * first step: settle()). (widen round 10) A CausalLM's values are made on that device, and a
         * value on another device of the same backend is moved too: made by the default project they were on the first GPU, and only the
         * class of the device was compared, so a step given ggml-cpu alone kept them and the optimizer's state on ggml-cuda:0 ("no memory on
         * ggml-cuda:0") */
        $names = isset($this->options['devices']) ? (array_is_list($this->options['devices']) ? $this->options['devices'] : array_keys($this->options['devices'])) : [];
        [$b1, $d1] = isset($this->options['device']) ? [$this->backend, $this->options['device']] : (count($names) === 1 ? explode(':', $names[0], 2) + [1 => null] : [null, null]);   /* (one device: named alone, or the one target of a placement with a cap) */
        $dev = match (true) {
            $b1 === 'ggml' && $d1 !== null => new \Skein\ggml\Device($d1),
            $b1 === 'pjrt' && $d1 !== null => new \Skein\pjrt\Device($d1),
            default => null,
        };
        $this->model = $model instanceof CausalLM ? $model->trainable($this->precision, project: $dev ? new \Skein\Project(["$b1:$d1"]) : null) : $model;
        $away = fn(Tensor $v) => $v->buffer->device->hostAccessible || get_class($v->buffer->device) !== get_class($dev) || ($v->buffer->device->name ?? null) !== ($dev->name ?? null);   /* (in host memory, or another device: by name, ggml-cpu:0 and ggml-cuda:0 are one class) */
        if ($dev && !$dev->hostAccessible) {
            foreach ($this->parameters + $this->buffers as $p) if ($away($p->value)) $p->value = $p->value->to($dev);
            if ($this->model instanceof CausalLM) foreach ($this->model->weights->values as $k => $v) if ($away($v)) $this->model->weights->values[$k] = $v->to($dev);
        }
        $this->state = $this->optimizer->state($this->values());
    }

    /**
     * One training step on $batch (name => Tensor, or a list of ints for an Int64 vector): the loss before the update. A CausalLM reads 'tokens'
     * ([T] or [B, T]); an Expression its holes; the other entries are for the loss. In Float16, a step whose gradients overflow makes no update
     * (the loss scaler halves its scale: $lossScaler->skipped counts these), so the next step on the same batch has the same loss.
     */
    public function step(array $batch): float
    {
        $batch = array_map(fn($v) => $v instanceof Tensor ? $v : Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]), $batch);
        if ($this->model instanceof CausalLM && !isset($batch['tokens'])) throw new \ValueError("A batch for a language model needs 'tokens' (its input)");
        if ($this->schedule) $this->optimizer->lr = $this->schedule->lr($this->steps);
        $values = $this->values();
        /* the optimizer's step number counts the updates made: a step the loss scaler skipped made none (AdamW's bias correction: the first
         * update divides its moments by 1 - beta^1, however many steps overflowed before it) */
        $t = $this->steps - ($this->lossScaler?->skipped ?? 0) + 1;
        $all = $values + $this->state + $batch + $this->optimizer->inputs($t);
        try {
            $g = $this->graph($batch, $all);
            if ($this->settle($g, $values, $all)) $all = $values + $this->state + $batch + $this->optimizer->inputs($t);
            $also = [];
            foreach ($this->buffers as $n => $p) if (isset($g->outputs["update.$n"])) $also["update.$n"] = $p->value;   /* (new values from the old: written over them) */
            $this->lastLoss = $this->optimizer->step($g, $values, $this->state, $t, array_intersect_key($batch, $g->inputs), $also);
        } catch (\Skein\DoesNotFitException|\RuntimeException $e) {
            if (!$e instanceof \Skein\DoesNotFitException && !str_contains($e->getMessage(), 'no memory')) throw $e;
            $ck = $this->model instanceof CausalLM && $this->model->checkpointable() ? ($this->model->checkpointLayers ? 'activation checkpointing is on already' : 'activation checkpointing (checkpointLayers: true)') : 'activation checkpointing (this model has none)';
            $smaller = $this->model instanceof CausalLM ? 'fewer tokens per batch' : 'a smaller batch';
            throw new \RuntimeException("The training step does not fit the devices: {$e->getMessage()} To make it fit: $smaller, $ck, or another device (or a larger memory cap for one)", 0, $e);
        }
        $this->lastInputs = array_intersect_key($all, $g->inputs);
        $this->steps++;
        return $this->lastLoss;
    }

    /**
     * (compiler round 16) Before a graph's first step over several devices: the optimizer's state goes where the plan reads it, as a
     * Generator's states do. Made beside its value on the first GPU, the state of an update the plan gave to another device (the CPU, when
     * the step does not fit the card) stayed on the card: the plan counted it on the other device, so the card held more than its limit, and
     * every step moved it down and its new value back up. True when a tensor moved.
     */
    private function settle(Graph $g, array $values, array $all): bool
    {
        if (isset($this->settled[$id = spl_object_id($g)]) || $this->backend !== 'auto' || count($this->options['devices'] ?? []) < 2) return false;
        $this->settled[$id] = true;
        $also = [];
        foreach ($this->buffers as $n => $p) if (isset($g->outputs["update.$n"])) $also["update.$n"] = $p->value;
        $plan = $this->project->placement($g, array_intersect_key($all, $g->inputs), $this->optimizer->destinations($g, $values, $this->state, $also));
        if (count(array_unique(array_column($plan['stages'], 'target'))) < 2) return false;
        $moved = false;
        foreach ($this->state as $k => $t) {
            $at = $plan['inputs'][$k] ?? null;
            if ($at === null || $at['backend'] !== 'ggml' || ($t->buffer->device->name ?? null) === $at['device']) continue;
            $this->state[$k] = $t->to(new \Skein\ggml\Device($at['device']));
            $moved = true;
        }
        return $moved;
    }

    /** whether a hole's shape is declared (its rank known) */
    private static function declared(Input $h): bool
    {
        try { $h->ndim; return true; } catch (\Error) { return false; }
    }

    /** the names of the trainable Parameters that $model reads only through callbacks (gradients stop at a callback) */
    private static function onlyThroughCallbacks(Expression|Graph $model, array $params): array
    {
        $roots = $model instanceof Graph ? array_values(array_filter($model->outputs, fn($e) => $e instanceof Expression)) : [$model];
        $reach = function (bool $cross) use ($roots): \SplObjectStorage {
            $seen = new \SplObjectStorage();
            $stack = $roots;
            while ($stack) {
                $e = array_pop($stack);
                if ($seen->offsetExists($e)) continue;
                $seen[$e] = true;
                if (!$cross && ($e instanceof \Skein\Callback || $e->op === \Skein\Op::Callback)) continue;
                foreach ($e->operands as $o) if ($o instanceof Expression) $stack[] = $o;
            }
            return $seen;
        };
        $direct = $reach(false);
        $all = $reach(true);
        $lost = [];
        foreach ($params as $n => $p) if ($all->offsetExists($p) && !$direct->offsetExists($p)) $lost[] = $n;
        return $lost;
    }

    /** $g in the project, where the steps run (the backend and its options) and under the training's settings */
    private function placed(Graph $g): Graph
    {
        $this->project->add($g, ...['backend' => $this->backend, 'options' => $this->options] + $this->settings);
        return $g;
    }

    /** the training graph for this batch's shapes (made once per shape), with activation checkpointing or without ($all: the step's inputs, for the plan) */
    private function graph(array $batch, array $all): Graph
    {
        $key = json_encode(array_map(fn(Tensor $t) => [$t->dtype->name, $t->shape->toArray()], $batch));
        if (isset($this->graphs[$key])) return $this->graphs[$key];
        $make = function (bool $ck) use ($batch): Graph {
            $in = [];
            $also = [];
            if (!$this->model instanceof CausalLM) {   /* the batch fills the model's holes; its other entries are Inputs of the loss */
                /* the model and the updates of its buffers, its holes typed as the batch (a hole without declared type: the batch's), the
                 * layers' Input 'training' true (a step trains: dropout on ...) */
                $outs = $this->model instanceof Graph ? $this->model->outputs : ['out' => $this->model];
                foreach ($this->buffers as $n => $p) if ($p->update !== null) $outs["update.$n"] = $p->update;
                $whole = new Graph($outs);
                $fill = [];
                foreach ($whole->inputs as $k => $h) {
                    if ($k === 'training' && !isset($batch['training'])) $fill[$k] = true;
                    elseif (isset($batch[$k]) && ($h->dtype === null || !self::declared($h))) $fill[$k] = new Input($k, $batch[$k]->dtype, $batch[$k]->shape->toArray());
                }
                if ($fill) $whole = $whole->withInputs($fill);
                $holes = $whole->inputs;
                foreach ($batch as $k => $t) $in[$k] = $holes[$k] ?? new Input($k, $t->dtype, $t->shape->toArray());
                $out = $this->model instanceof Graph ? array_intersect_key($whole->outputs, $this->model->outputs) : $whole->outputs['out'];
                $loss = ($this->loss)($out, $in);
                foreach ($whole->outputs as $k => $e) if (str_starts_with($k, 'update.')) $also[$k] = $e;
                return $this->placed($this->optimizer->graph($loss, $this->parameters, $also));
            } else {
                $this->model->checkpointLayers = $ck;
                $shape = $batch['tokens']->shape->toArray();
                $fwd = count($shape) === 2 ? $this->model->forward($shape[1], $shape[0]) : $this->model->forward($shape[0]);
                foreach ($batch as $k => $t) $in[$k] = $fwd->inputs[$k] ?? new Input($k, $t->dtype, $t->shape->toArray());
                $out = $fwd->outputs;
            }
            return $this->placed($this->optimizer->graph(($this->loss)($out, $in), $this->inputs(), $also));
        };
        if ($this->checkpointLayers !== null || $this->backend !== 'auto' || !$this->model instanceof CausalLM || !$this->model->checkpointable()) {
            if ($this->checkpointLayers && !($this->model instanceof CausalLM && $this->model->checkpointable())) throw new \LogicException('This model has no activation checkpointing (CausalLM::checkpointable())');
            return $this->graphs[$key] = $make($this->checkpointLayers ?? false);
        }
        /* automatic: on when the step does not fit the devices without it, or fits fewer devices with it (a GPU alone instead of a GPU and
         * the CPU). Checkpointing frees the layers' activations, not the weights, their gradients or the optimizer's state: where those
         * dominate (short sequences) it changes little, and the plan says so by fitting either way */
        $in = fn(Graph $g) => array_intersect_key($all, $g->inputs);
        /* (widen round 15) the plan of the step as step() runs it: its new values written into the old ones' memory. Without, a first plan
         * counted them as state of their own (a 12-layer llama: 10.4 MB, not 5.2) and refused a checkpointed step that then ran */
        $into = function (Graph $g) {
            $also = [];
            foreach ($this->buffers as $n => $p) if (isset($g->outputs["update.$n"])) $also["update.$n"] = $p->value;
            return $this->optimizer->destinations($g, $this->values(), $this->state, $also);
        };
        $activations = fn(array $p) => max(array_column($p['stages'], 'activations'));   // (the largest stage's: those of several devices are not one memory)
        $targets = fn(array $p) => count(array_unique(array_column($p['stages'], 'target')));
        $relaxed = fn(array $p) => in_array(true, array_column($p['stages'], 'relaxed'), true);   // (a limit is guidance: the plan's weights and state fit, its temporary memory does not)
        $kept = $make(false);
        try {
            $off = $this->project->placement($kept, $in($kept), $into($kept));
            $acts = $activations($off);
        } catch (\Skein\DoesNotFitException $e) {
            $off = null;
            $acts = $e->breakdown['activations'] ?? null;
        }
        $use = false;
        $under = false;
        if ($off === null || $targets($off) > 1 || $relaxed($off)) {
            $ck = $make(true);
            $on = $this->project->placement($ck, $in($ck), $into($ck));   // (does not fit either: the error says what to do, step())
            $under = $off !== null && $targets($on) >= $targets($off) && $relaxed($off) && !$relaxed($on);   // (checkpointing gets the temporary memory under the limits)
            $use = $off === null || $targets($on) < $targets($off) || $under;
        }
        $this->checkpointWhy[$key] = $use
            ? 'Activation checkpointing is on: ' . ($off === null ? 'without it the step does not fit the devices' : ($under ? "without it the step's temporary memory goes over the devices' limits, with it it does not" : "without it the step needs {$targets($off)} devices, with it {$targets($on)}")) . '. ' . $this->checkpointCost($batch, $acts === null ? null : $acts - $activations($on))
            : 'Activation checkpointing is off: the step fits the devices without it (checkpointLayers: true turns it on).';
        $this->model->checkpointLayers = $use;
        return $this->graphs[$key] = $use ? $ck : $kept;
    }

    /**
     * what checkpointing costs, in words: the layers computed again and that work as a share of the step's (the products of the weights and the
     * attention's, counted: a training step is about three forward passes of work, and the layers' forward pass is done once more), and the memory
     * it saves ($saved bytes: the activations of the plan without it less those with it, estimated; null: not known)
     */
    private function checkpointCost(array $batch, ?int $saved): string
    {
        $layers = (int)$this->model->config['num_hidden_layers'];
        $shape = $batch['tokens']->shape->toArray();
        $t = end($shape);
        $inLayers = $other = 0;
        foreach ($this->model->parameters() as $name => $v) {
            $n = array_product($v->shape->toArray());
            if (str_contains($name, 'layers.')) $inLayers += $n; else $other += $n;
        }
        $layerWork = $inLayers + $layers * 2 * $t * $this->model->hiddenSize();   // (per token: each weight once, and the attention's two products over t positions)
        $share = $layerWork / (3 * ($layerWork + $other));
        return sprintf('It computes the %d layers again in the backward pass: about %d%% more compute per step%s.', $layers, round(100 * $share),
            $saved === null || $saved <= 0 ? '' : sprintf(', and saves about %.1f GB of activations by the plan\'s estimate', $saved / 1e9));
    }

    /**
     * Where the last step ran and why, as Project::placement() gives it: 'explain' is the plan in plain words (which device does the main work,
     * which weights, tables or optimizer state live on another device and what moves between them), 'stages' the parts in order. Before the
     * first step there is no plan: an error.
     */
    public function placement(): array
    {
        $g = end($this->graphs) ?: throw new \LogicException('No step has run yet: the plan is made at the first step');
        $p = $this->project->placement($g, $this->lastInputs);
        $p['explain'][] = $this->precisionWhy;
        if (isset($this->checkpointWhy[key($this->graphs)])) $p['explain'][] = $this->checkpointWhy[key($this->graphs)];
        return $p;
    }

    /** the devices the training runs on ("ggml-cuda:0", ...; "reference" for the reference backend) */
    public function devices(): array
    {
        if (isset($this->options['devices'])) return array_map(fn($t) => explode(':', $t, 2)[1] ?? $t, array_is_list($this->options['devices']) ? $this->options['devices'] : array_keys($this->options['devices']));
        return [$this->options['device'] ?? $this->backend];
    }

    /** the values being trained, by name */
    public function values(): array
    {
        return $this->model instanceof CausalLM ? $this->model->parameters() : array_map(fn(Parameter $p) => $p->value, $this->parameters);
    }

    /** the Inputs that stand for them in the training graph (a CausalLM's) */
    private function inputs(): array
    {
        return $this->model->parameterInputs();
    }

    /**
     * writes the weights, the optimizer's state, the step, the optimizer's settings and the loss scale to the directory $dir (an Expression: its
     * Parameters that are not trained too: batch norm's running statistics, an Rng's counter). Parameters are saved by name: two of one name
     * (Skein\nn\parameters() calls the second "<name>#2") are an error: name the layers apart (name: 'fc1')
     */
    public function save(string $dir): void
    {
        foreach ($this->parameters + $this->buffers as $n => $_) if (str_contains($n, '#'))
            throw new \ValueError("save(): two Parameters are named '" . preg_replace('/#\d+$/', '', $n) . "': name the layers apart (new Linear(8, 16, name: 'fc1'))");
        if (!is_dir($dir) && !mkdir($dir, 0777, true)) throw new \RuntimeException("Cannot make the directory $dir");
        $meta = ['trainer.precision' => $this->precision->name] + ($this->model instanceof CausalLM ? ['trainer.model' => (string)$this->model->source] : []);
        if ($this->lossScaler) $meta += ['trainer.loss_scale' => (string)$this->lossScaler->scale, 'trainer.loss_scale_skipped' => (string)$this->lossScaler->skipped];
        $g = end($this->graphs) ?: null;
        $buffers = [];
        foreach ($this->buffers as $k => $p) $buffers["buffer.$k"] = $p->value;
        $plans = $g ? ($this->project->stats($g)['plans'] ?? []) : [];
        Checkpoint::save($this->values(), "$dir/checkpoint.safetensors", $this->steps, $this->state + $buffers, null, $this->optimizer, $meta, policy: $plans ? (end($plans)['policy'] ?? null) : null);
    }

    /**
     * Continues the training saved in $dir: the same weights, optimizer state and settings, step count and loss scale. The loss (and a schedule)
     * are code, so they are given again, and so is an Expression or a Graph (built again: its Parameters get the saved numbers by name); a CausalLM
     * defaults to the checkpoint's model directory. The other arguments are the constructor's.
     */
    public static function resume(string $dir, \Closure $loss, CausalLM|Expression|Graph|null $model = null, ?Schedule $schedule = null, ?array $devices = null,
        ?string $backend = null, array $options = [], ?\Skein\Project $project = null): self
    {
        $c = Checkpoint::load("$dir/checkpoint.safetensors");
        $m = $c->metadata;
        $model ??= \Skein\models\load($m['trainer.model'] ?? throw new \RuntimeException("$dir: the checkpoint does not say which model it trained (an Expression: give it)"));
        $opt = Optimizer::fromConfig($m['optimizer'], json_decode($m['optimizer.config'], true, 512, JSON_THROW_ON_ERROR));
        $scaler = isset($m['trainer.loss_scale']) ? new LossScaler((float)$m['trainer.loss_scale']) : false;
        if ($scaler) $scaler->skipped = (int)($m['trainer.loss_scale_skipped'] ?? 0);
        $t = new self($model, $loss, $opt, $schedule, constant(DType::class . '::' . $m['trainer.precision']), $scaler, $devices, $backend, $options,
            project: $project, settings: $c->settings());   /* (the recorded settings: the same run as before) */
        if ($t->model instanceof CausalLM) {
            $p = $t->values();
            $t->model->weights->put(array_intersect_key($c->values, $p));   /* (made where the project computes, as the first values were, in one graph: not the checkpoint's host memory) */
        } else {
            $saved = $c->values;
            foreach ($c->state as $k => $v) if (str_starts_with($k, 'buffer.')) $saved[substr($k, 7)] = $v;
            \Skein\nn\load_into($t->parameters + $t->buffers, $saved);
        }
        foreach ($c->state as $k => $v) if (isset($t->state[$k])) $t->state[$k] = \Skein\nn\internal\placed_like($v, $t->state[$k]);
        $t->steps = $c->step;
        $t->precisionWhy = "Training precision: {$t->precision->name} (recorded in the checkpoint).";
        return $t;
    }

    /** [backend, options, the targets to measure the precision on (null: none)] */
    private static function target(?array $devices, ?string $backend, array $options): array
    {
        if ($backend !== null) return [$backend, $options, $backend === 'reference' ? null : [[$backend, $options]]];
        $ggml = \Skein\backends()['ggml'] ?? [];
        $devices ??= array_map(fn($d) => "ggml:$d", array_values(array_filter($ggml, fn($d) => !str_starts_with($d, 'ggml-rpc'))));
        if (!$devices) return ['reference', [], null];
        $names = array_is_list($devices) ? $devices : array_keys($devices);   /* (a map: target => memory cap) */
        $measure = array_map(function ($t) { [$b, $d] = explode(':', $t, 2); return [$b, ['device' => $d]]; }, $names);
        return ['auto', $options + ['devices' => $devices], $measure];
    }

    /**
     * the training dtype of the fastest of the targets (the one whose Float32 products are fastest does the heavy work) under prefer $prefer
     * (training_precision()), and why in words
     */
    private static function measuredPrecision(array $targets, string $prefer): array
    {
        if ($prefer !== 'speed') return [DType::Float32, "Training precision: Float32 (prefer '$prefer': Float32 whatever the devices measure)."];
        $best = $where = null;
        foreach ($targets as [$b, $o]) {
            $p = training_precision($b, $o, prefer: $prefer);
            if ($best === null || ($p['speeds']['Float32'] ?? 0) > ($best['speeds']['Float32'] ?? 0)) [$best, $where] = [$p, $b . ':' . ($o['device'] ?? '')];
        }
        $s = $best['speeds'];
        $x = fn(string $k) => isset($s[$k], $s['Float32']) && $s['Float32'] > 0 ? sprintf('%.2fx', $s[$k] / $s['Float32']) : 'none';
        return [$best['dtype'], sprintf("Training precision: %s (prefer 'speed': %s on %s, Float16 products %s as fast as Float32's, BFloat16 %s; half precision unless Float32 is 2.5x as fast, BFloat16 unless under 0.5x Float16).",
            $best['dtype']->name, $best['source'] === 'cached' ? 'cached from an earlier measurement' : $best['source'], $where, $x('Float16'), $x('BFloat16'))];
    }
}

