<?php
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use Skein\models\CausalLM;
use Skein\nn\Module;

/**
 * Trains a model: one call of step() per batch. The model is layers (a Skein\nn\Module), a Model (any function of trainable values) or a language
 * model (CausalLM); a batch is any named tensors, and the loss any function of the model's outputs and the batch.
 *
 *   $net = new Net($rng);                                                       // examples/train_cnn.php
 *   $train = new Trainer($net, loss: fn($b) => cross_entropy($net($b['images']), $b['labels']));
 *
 *   $model = new Model($values, fn($p, $b) => ['scores' => ...]);              // examples/train_classifier.php
 *   $train = new Trainer($model,
 *       loss: fn($out, $batch) => Skein\cross_entropy($out['scores'], $batch['labels']),
 *       optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
 *       schedule: Schedule::warmupCosine(peak: 1e-2, warmup: 3, steps: 40));
 *   foreach ($batches as $batch) $loss = $train->step($batch);   // $batch: ['points' => Tensor, 'labels' => Tensor]
 *   $train->save('ckpt/');
 *   $train = Trainer::resume('ckpt/', loss: ..., model: $model);
 *
 * A CausalLM (Skein\models\load($dir)) reads the batch's 'tokens' and gives 'logits'; Skein\text\next_token_batch() makes such batches.
 *
 * What it decides, each overridable by a named argument of the constructor:
 * - where it runs ($devices): every device of the ggml plugin (GPUs and the CPU), placed by the planner; else the reference backend;
 * - the dtype a CausalLM computes in ($precision): training_precision() of the fastest device (BFloat16, Float16, or Float32); the weights are
 *   kept and updated in Float32 when it is narrower (master weights). A Model computes as its function does, in the dtypes of its values;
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
    /** the model being trained: the Model given, or the trainable copy of a CausalLM (CausalLM::trainable(): its parameters() are the weights), or the Model a Module's layers make */
    public readonly CausalLM|Model $model;
    /** the layers given (a Module), null: none; training writes into their weights and buffers */
    public readonly ?Module $module;
    /** steps done so far */
    public int $steps = 0;
    /** the dtype a CausalLM computes in (a Model: Float32 unless given; its function decides) */
    public readonly DType $precision;
    public readonly ?LossScaler $lossScaler;
    /** the loss of the last step */
    public ?float $lastLoss = null;

    /** @var array<string, Tensor> the optimizer's state ("<slot>.<name>") */
    private array $state;
    /** @var array<string, Graph> the training graph per batch shape */
    private array $graphs = [];
    private string $backend;
    private array $options;
    /** the inputs of the last step (placement() plans for them) */
    private array $lastInputs = [];
    /** per batch shape: why activation checkpointing is on or off (a line of placement()'s 'explain'), when it was decided by the plan */
    private array $checkpointWhy = [];

    /**
     * @param \Closure $loss fn(array $out, array $batch): Expression, the loss to make smaller: $out the model's outputs (a CausalLM's 'logits':
     *        [T, vocab] or [B, T, vocab]), $batch the batch's values as graph inputs, under the keys step() gets. A Module: fn(array $batch), which
     *        calls the layers itself (fn($b) => cross_entropy($net($b['images']), $b['labels']))
     * @param ?DType $precision the dtype a CausalLM computes in (null: measured, training_precision())
     * @param LossScaler|bool|null $lossScaling a scaler, false for none, null: one when the model computes in Float16
     * @param ?array $devices the devices to train on, as placement targets ("ggml:ggml-cuda:0", ...), or a map of them to memory caps
     *        (["ggml:ggml-cuda:0" => '6G', ...]: the plan uses at most that much there) (null: all of the ggml plugin's)
     * @param ?string $backend one backend for the whole step instead of a placement ('reference', 'ggml', 'pjrt'), with $backendOptions
     * @param ?bool $checkpointLayers activation checkpointing (CausalLM::$checkpointLayers) on or off; null: on when the step does not fit the
     *        devices without it or fits fewer devices with it (with a placement over devices; one backend: off)
     */
    public function __construct(CausalLM|Model|Module $model, private \Closure $loss, public readonly Optimizer $optimizer = new AdamW(), public readonly ?Schedule $schedule = null,
        ?DType $precision = null, LossScaler|bool|null $lossScaling = null, ?array $devices = null, ?string $backend = null, array $backendOptions = [],
        public readonly ?bool $checkpointLayers = null)
    {
        [$this->backend, $this->options, $measure] = self::target($devices, $backend, $backendOptions);
        $this->precision = $precision ?? ($measure && $model instanceof CausalLM ? self::measuredPrecision($measure) : DType::Float32);
        $this->lossScaler = $lossScaling instanceof LossScaler ? $lossScaling : ($lossScaling === false || ($lossScaling === null && $this->precision !== DType::Float16) ? null : new LossScaler());
        $this->optimizer->lossScaler = $this->lossScaler;
        $this->module = $model instanceof Module ? $model : null;
        if ($model instanceof Module) {   /* the layers as a Model: their weights the values (the same tensors), their buffers, their Rng; the loss calls the layers */
            $user = $loss;
            $model = new Model($model->parameters(), function (array $p, array $b, bool $training) use ($user) {
                [$l, $buffers] = $this->module->with($p, $training, fn() => $user($b));
                return ['loss' => $l, 'buffers' => $buffers];
            }, $model->buffers(), $model->rng());
            $this->loss = fn(array $out) => $out['loss'];
        }
        $this->model = $model instanceof CausalLM ? $model->trainable($this->precision) : $model;
        $this->state = $this->optimizer->state($this->values());
    }

    /**
     * One training step on $batch (name => Tensor, or a list of ints for an Int64 vector): the loss before the update. A CausalLM reads 'tokens'
     * ([T] or [B, T]); a Model's function reads what it reads; the other entries are for the loss.
     */
    public function step(array $batch): float
    {
        $batch = array_map(fn($v) => $v instanceof Tensor ? $v : Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]), $batch);
        if ($this->model instanceof CausalLM && !isset($batch['tokens'])) throw new \ValueError("A batch for a language model needs 'tokens' (its input)");
        if ($this->schedule) $this->optimizer->lr = $this->schedule->lr($this->steps);
        $values = $this->values();
        $model = $this->model instanceof Model ? $this->model->buffers + ($this->model->rng?->inputs() ?? []) : [];   /* (the rng's inputs: once its graph is made) */
        $all = $values + $this->state + $batch + $model + $this->optimizer->inputs($this->steps + 1);
        try {
            $g = $this->graph($batch, $all);
            if ($this->model instanceof Model) $model = $this->model->buffers + ($this->model->rng?->inputs() ?? []);
            $also = $this->model instanceof Model ? array_intersect_key($this->model->buffers, $g->outputs) : [];   /* (new values computed from the old: written over them) */
            $this->lastLoss = $this->optimizer->step($g, $values, $this->state, $this->steps + 1, array_intersect_key($batch + $model, $g->inputs), $also);
        } catch (\Skein\DoesNotFitException|\RuntimeException $e) {
            if (!$e instanceof \Skein\DoesNotFitException && !str_contains($e->getMessage(), 'no memory')) throw $e;
            $ck = $this->model instanceof CausalLM && $this->model->checkpointable() ? ($this->model->checkpointLayers ? 'activation checkpointing is on already' : 'activation checkpointing (checkpointLayers: true)') : 'activation checkpointing (this model has none)';
            $smaller = $this->model instanceof CausalLM ? 'fewer tokens per batch' : 'a smaller batch';
            throw new \RuntimeException("The training step does not fit the devices: {$e->getMessage()} To make it fit: $smaller, $ck, or another device (or a larger memory cap for one)", 0, $e);
        }
        $this->lastInputs = array_intersect_key($all + $model, $g->inputs);
        if ($this->model instanceof Model) $this->model->rng?->advance();
        $this->steps++;
        return $this->lastLoss;
    }

    /** the training graph for this batch's shapes (made once per shape), with activation checkpointing or without ($all: the step's inputs, for the plan) */
    private function graph(array $batch, array $all): Graph
    {
        $key = json_encode(array_map(fn(Tensor $t) => [$t->dtype->name, $t->shape->toArray()], $batch));
        if (isset($this->graphs[$key])) return $this->graphs[$key];
        $make = function (bool $ck) use ($batch): Graph {
            $in = [];
            $also = [];
            if ($this->model instanceof Model) {
                foreach ($batch as $k => $t) $in[$k] = new Input($k, $t->dtype, $t->shape->toArray());
                $out = $this->model->outputs($in);
                $also = $out['buffers'] ?? [];
                unset($out['buffers']);
            } else {
                $this->model->checkpointLayers = $ck;
                $shape = $batch['tokens']->shape->toArray();
                $fwd = count($shape) === 2 ? $this->model->forward($shape[1], $shape[0]) : $this->model->forward($shape[0]);
                foreach ($batch as $k => $t) $in[$k] = $fwd->inputs[$k] ?? new Input($k, $t->dtype, $t->shape->toArray());
                $out = $fwd->outputs;
            }
            return $this->optimizer->graph(($this->loss)($out, $in), $this->inputs(), $also)->withBackend($this->backend, $this->options);
        };
        if ($this->checkpointLayers !== null || $this->backend !== 'auto' || !$this->model instanceof CausalLM || !$this->model->checkpointable()) {
            if ($this->checkpointLayers && !($this->model instanceof CausalLM && $this->model->checkpointable())) throw new \LogicException('This model has no activation checkpointing (CausalLM::checkpointable())');
            return $this->graphs[$key] = $make($this->checkpointLayers ?? false);
        }
        /* automatic: on when the step does not fit the devices without it, or fits fewer devices with it (a GPU alone instead of a GPU and
         * the CPU). Checkpointing frees the layers' activations, not the weights, their gradients or the optimizer's state: where those
         * dominate (short sequences) it changes little, and the plan says so by fitting either way */
        $in = fn(Graph $g) => array_intersect_key($all, $g->inputs);
        $activations = fn(array $p) => max(array_column($p['stages'], 'activations'));   // (the largest stage's: those of several devices are not one memory)
        $targets = fn(array $p) => count(array_unique(array_column($p['stages'], 'target')));
        $kept = $make(false);
        try {
            $off = $kept->placement($in($kept));
            $acts = $activations($off);
        } catch (\Skein\DoesNotFitException $e) {
            $off = null;
            $acts = $e->breakdown['activations'] ?? null;
        }
        $use = false;
        if ($off === null || $targets($off) > 1) {
            $ck = $make(true);
            $on = $ck->placement($in($ck));   // (does not fit either: the error says what to do, step())
            $use = $off === null || $targets($on) < $targets($off);
        }
        $this->checkpointWhy[$key] = $use
            ? 'Activation checkpointing is on: ' . ($off === null ? 'without it the step does not fit the devices' : "without it the step needs {$targets($off)} devices, with it {$targets($on)}") . '. ' . $this->checkpointCost($batch, $acts === null ? null : $acts - $activations($on))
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
     * Where the last step ran and why, as Graph::placement() gives it: 'explain' is the plan in plain words (which device does the main work,
     * which weights, tables or optimizer state live on another device and what moves between them), 'stages' the parts in order. Before the
     * first step there is no plan: an error.
     */
    public function placement(): array
    {
        $g = end($this->graphs) ?: throw new \LogicException('No step has run yet: the plan is made at the first step');
        $p = $g->placement($this->lastInputs);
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
        return $this->model instanceof Model ? $this->model->values : $this->model->parameters();
    }

    /** the Inputs that stand for them in the training graph */
    private function inputs(): array
    {
        return $this->model instanceof Model ? array_intersect_key($this->model->inputs, $this->model->values) : $this->model->parameterInputs();
    }

    /** writes the weights, the optimizer's state, the step, the optimizer's settings and the loss scale to the directory $dir (a Model: its buffers and its Rng's position too) */
    public function save(string $dir): void
    {
        if (!is_dir($dir) && !mkdir($dir, 0777, true)) throw new \RuntimeException("Cannot make the directory $dir");
        $meta = ['trainer.precision' => $this->precision->name] + ($this->model instanceof CausalLM ? ['trainer.model' => (string)$this->model->source] : []);
        if ($this->lossScaler) $meta += ['trainer.loss_scale' => (string)$this->lossScaler->scale, 'trainer.loss_scale_skipped' => (string)$this->lossScaler->skipped];
        $g = end($this->graphs) ?: null;
        $buffers = [];
        if ($this->model instanceof Model) foreach ($this->model->buffers as $k => $v) $buffers["buffer.$k"] = $v;
        Checkpoint::save("$dir/checkpoint.safetensors", $this->steps, $this->values(), $this->state + $buffers, $this->model instanceof Model ? $this->model->rng : null, $this->optimizer, $meta, graph: $g);
    }

    /**
     * Continues the training saved in $dir: the same weights, optimizer state and settings, step count and loss scale. The loss (and a schedule)
     * are code, so they are given again, and so is a Model (its function); a CausalLM defaults to the checkpoint's model directory. The other
     * arguments are the constructor's.
     */
    public static function resume(string $dir, \Closure $loss, CausalLM|Model|Module|null $model = null, ?Schedule $schedule = null, ?array $devices = null,
        ?string $backend = null, array $backendOptions = []): self
    {
        $c = Checkpoint::load("$dir/checkpoint.safetensors");
        $m = $c->metadata;
        $model ??= \Skein\models\load($m['trainer.model'] ?? throw new \RuntimeException("$dir: the checkpoint does not say which model it trained (a Model: give it)"));
        $opt = Optimizer::fromConfig($m['optimizer'], json_decode($m['optimizer.config'], true, 512, JSON_THROW_ON_ERROR));
        $scaler = isset($m['trainer.loss_scale']) ? new LossScaler((float)$m['trainer.loss_scale']) : false;
        if ($scaler) $scaler->skipped = (int)($m['trainer.loss_scale_skipped'] ?? 0);
        if ($model instanceof Module) {   /* (the layers get the saved values; the Trainer's Model is made of them) */
            $saved = $c->values;
            foreach ($c->state as $k => $v) if (str_starts_with($k, 'buffer.')) $saved[substr($k, 7)] = $v;
            $model->load($saved);
        }
        $t = new self($model, $loss, $opt, $schedule, constant(DType::class . '::' . $m['trainer.precision']), $scaler, $devices, $backend, $backendOptions);
        if ($ctx = $c->context()) $opt->context = $ctx;
        $p = $t->values();
        if (!$t->module) foreach ($c->values as $k => $v) if (isset($p[$k])) { if ($t->model instanceof Model) $t->model->values[$k] = $v; else $t->model->weights->values[$k] = $v; }
        foreach ($c->state as $k => $v) {
            if (isset($t->state[$k])) $t->state[$k] = $v;
            elseif (!$t->module && str_starts_with($k, 'buffer.') && $t->model instanceof Model && isset($t->model->buffers[substr($k, 7)])) $t->model->buffers[substr($k, 7)] = $v;
        }
        if ($t->model instanceof Model && $t->model->rng && ($r = $c->rng())) [$t->model->rng->seed, $t->model->rng->offset] = [$r->seed, $r->offset];
        $t->steps = $c->step;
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
        if (count($devices) === 1 && array_is_list($devices)) return [$measure[0][0], $measure[0][1], $measure];
        return ['auto', $options + ['devices' => $devices], $measure];
    }

    /** the training dtype of the fastest of the targets (the one whose Float32 products are fastest does the heavy work) */
    private static function measuredPrecision(array $targets): DType
    {
        $best = null;
        foreach ($targets as [$b, $o]) {
            $p = training_precision($b, $o);
            if ($best === null || ($p['speeds']['Float32'] ?? 0) > ($best['speeds']['Float32'] ?? 0)) $best = $p;
        }
        return $best['dtype'];
    }
}

