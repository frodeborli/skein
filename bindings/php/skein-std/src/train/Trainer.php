<?php
namespace Skein\train;

use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Graph, Input};
use Skein\models\CausalLM;

/**
 * Trains a model: one call of step() per batch.
 *
 *   $model = Skein\models\load($dir);
 *   $train = new Trainer($model,
 *       loss: fn($out, $batch) => Skein\cross_entropy($out['logits'], $batch['targets']),
 *       optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
 *       schedule: Schedule::warmupCosine(peak: 1e-2, warmup: 3, steps: 40));
 *   foreach ($batches as $batch) $loss = $train->step($batch);   // $batch: next_token_batch($tokens), or any arrays of inputs
 *   $train->save('ckpt/');
 *   $train = Trainer::resume('ckpt/', loss: ...);
 *
 * What it decides, each overridable by a named argument of the constructor:
 * - where it runs ($devices): every device of the ggml plugin (GPUs and the CPU), placed by the planner; else the reference backend;
 * - the dtype the model computes in ($precision): training_precision() of the fastest device (BFloat16, Float16, or Float32); the weights are kept
 *   and updated in Float32 when it is narrower (master weights);
 * - loss scaling ($lossScaling): a LossScaler when the model computes in Float16, none otherwise;
 * - the optimizer's state (zeros at first), the step count (the schedule's position and Adam's bias correction), the training graph (made at the
 *   first step of each batch shape).
 *
 * The parts underneath are usable on their own: examples/train_explained.php builds the same training step by hand.
 */
final class Trainer
{
    /** the trainable copy of the model (CausalLM::trainable()): its parameters() are the weights being trained */
    public readonly CausalLM $model;
    /** steps done so far */
    public int $steps = 0;
    /** the dtype the model computes in */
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

    /**
     * @param \Closure $loss fn(array $out, array $batch): Expression, the loss to make smaller: $out the model's outputs ('logits': [T, vocab] or
     *        [B, T, vocab]), $batch the batch's values as graph inputs, under the keys step() gets
     * @param ?DType $precision the dtype the model computes in (null: measured, training_precision())
     * @param LossScaler|bool|null $lossScaling a scaler, false for none, null: one when the model computes in Float16
     * @param ?array $devices the devices to train on, as placement targets ("ggml:ggml-cuda:0", ...), or a map of them to memory caps
     *        (["ggml:ggml-cuda:0" => '6G', ...]: the plan uses at most that much there) (null: all of the ggml plugin's)
     * @param ?string $backend one backend for the whole step instead of a placement ('reference', 'ggml', 'pjrt'), with $backendOptions
     */
    public function __construct(CausalLM $model, private \Closure $loss, public readonly Optimizer $optimizer = new AdamW(), public readonly ?Schedule $schedule = null,
        ?DType $precision = null, LossScaler|bool|null $lossScaling = null, ?array $devices = null, ?string $backend = null, array $backendOptions = [])
    {
        [$this->backend, $this->options, $measure] = self::target($devices, $backend, $backendOptions);
        $this->precision = $precision ?? ($measure ? self::measuredPrecision($measure) : DType::Float32);
        $this->lossScaler = $lossScaling instanceof LossScaler ? $lossScaling : ($lossScaling === false || ($lossScaling === null && $this->precision !== DType::Float16) ? null : new LossScaler());
        $this->optimizer->lossScaler = $this->lossScaler;
        $this->model = $model->trainable($this->precision);
        $this->state = $this->optimizer->state($this->model->parameters());
    }

    /**
     * One training step on $batch (name => Tensor, or a list of ints for an Int64 vector): the loss before the update. The model's input is
     * 'tokens' ([T] or [B, T]); the other entries are for the loss.
     */
    public function step(array $batch): float
    {
        $batch = array_map(fn($v) => $v instanceof Tensor ? $v : Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]), $batch);
        if (!isset($batch['tokens'])) throw new \ValueError("A batch needs 'tokens' (the model's input)");
        $g = $this->graph($batch);
        if ($this->schedule) $this->optimizer->lr = $this->schedule->lr($this->steps);
        $values = $this->model->parameters();
        $data = array_intersect_key($batch, $g->inputs);
        $this->lastLoss = $this->optimizer->step($g, $values, $this->state, $this->steps + 1, $data);
        $this->lastInputs = array_intersect_key($values + $this->state + $data + $this->optimizer->inputs($this->steps + 1), $g->inputs);
        $this->steps++;
        return $this->lastLoss;
    }

    /** the training graph for this batch's shapes (made once per shape) */
    private function graph(array $batch): Graph
    {
        $key = json_encode(array_map(fn(Tensor $t) => [$t->dtype->name, $t->shape->toArray()], $batch));
        if (isset($this->graphs[$key])) return $this->graphs[$key];
        $shape = $batch['tokens']->shape->toArray();
        $fwd = count($shape) === 2 ? $this->model->forward($shape[1], $shape[0]) : $this->model->forward($shape[0]);
        $in = [];
        foreach ($batch as $k => $t) $in[$k] = $fwd->inputs[$k] ?? new Input($k, $t->dtype, $t->shape->toArray());
        $loss = ($this->loss)($fwd->outputs, $in);
        return $this->graphs[$key] = $this->optimizer->graph($loss, $this->model->parameterInputs())->withBackend($this->backend, $this->options);
    }

    /**
     * Where the last step ran and why, as Graph::placement() gives it: 'explain' is the plan in plain words (which device does the main work,
     * which weights, tables or optimizer state live on another device and what moves between them), 'stages' the parts in order. Before the
     * first step there is no plan: an error.
     */
    public function placement(): array
    {
        $g = end($this->graphs) ?: throw new \LogicException('No step has run yet: the plan is made at the first step');
        return $g->placement($this->lastInputs);
    }

    /** the devices the training runs on ("ggml-cuda:0", ...; "reference" for the reference backend) */
    public function devices(): array
    {
        if (isset($this->options['devices'])) return array_map(fn($t) => explode(':', $t, 2)[1] ?? $t, array_is_list($this->options['devices']) ? $this->options['devices'] : array_keys($this->options['devices']));
        return [$this->options['device'] ?? $this->backend];
    }

    /** writes the weights, the optimizer's state, the step, the optimizer's settings and the loss scale to the directory $dir */
    public function save(string $dir): void
    {
        if (!is_dir($dir) && !mkdir($dir, 0777, true)) throw new \RuntimeException("Cannot make the directory $dir");
        $meta = ['trainer.model' => (string)$this->model->source, 'trainer.precision' => $this->precision->name];
        if ($this->lossScaler) $meta += ['trainer.loss_scale' => (string)$this->lossScaler->scale, 'trainer.loss_scale_skipped' => (string)$this->lossScaler->skipped];
        $g = end($this->graphs) ?: null;
        Checkpoint::save("$dir/checkpoint.safetensors", $this->steps, $this->model->parameters(), $this->state, null, $this->optimizer, $meta, graph: $g);
    }

    /**
     * Continues the training saved in $dir: the same weights, optimizer state and settings, step count and loss scale. The loss (and a schedule)
     * are code, so they are given again; $model defaults to the checkpoint's model directory. The other arguments are the constructor's.
     */
    public static function resume(string $dir, \Closure $loss, ?CausalLM $model = null, ?Schedule $schedule = null, ?array $devices = null,
        ?string $backend = null, array $backendOptions = []): self
    {
        $c = Checkpoint::load("$dir/checkpoint.safetensors");
        $m = $c->metadata;
        $model ??= \Skein\models\load($m['trainer.model'] ?? throw new \RuntimeException("$dir: the checkpoint does not say which model it trained"));
        $opt = Optimizer::fromConfig($m['optimizer'], json_decode($m['optimizer.config'], true, 512, JSON_THROW_ON_ERROR));
        $scaler = isset($m['trainer.loss_scale']) ? new LossScaler((float)$m['trainer.loss_scale']) : false;
        if ($scaler) $scaler->skipped = (int)($m['trainer.loss_scale_skipped'] ?? 0);
        $t = new self($model, $loss, $opt, $schedule, constant(DType::class . '::' . $m['trainer.precision']), $scaler, $devices, $backend, $backendOptions);
        if ($ctx = $c->context()) $opt->context = $ctx;
        $p = $t->model->parameters();
        foreach ($c->values as $k => $v) if (isset($p[$k])) $t->model->weights->values[$k] = $v;
        foreach ($c->state as $k => $v) if (isset($t->state[$k])) $t->state[$k] = $v;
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

