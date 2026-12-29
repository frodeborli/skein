<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * A neural ODE trained through an adaptive solver (dopri5.php: Dormand-Prince as one while_loop) against torchdiffeq (reference.py writes the
 * data, the initial weights, the batches and its results):
 *   1. the true spiral (dy/dt = y^3 A, t in [0, 25], 1000 outputs) against torchdiffeq's
 *   2. one batch at the initial weights: the trajectory, the loss and the gradients (backpropagation through the solver; torchdiffeq's odeint and,
 *      for reference, its adjoint method)
 *   3. training: AdamW (lr 1e-3, no weight decay) on the same batches, the losses and the final weights
 * php compare.php ref.npz [backend] [option=value ...]   (backend default: reference; e.g. "ggml device=ggml-cpu:0", "pjrt")
 */
require __DIR__ . '/../../skein-std/vendor/autoload.php';
require __DIR__ . '/dopri5.php';

use Buffers\{Buffer, CpuDevice, DType, Tensor};
use Skein\{Graph, Input};
use Skein\train\AdamW;
use Skein\{Abs, Cast, Concat, Contiguous, MatMul, Mean, Reshape, Slice, Take, Tanh};

$ref = Skein\load($argv[1])->outputs;
$backend = $argv[2] ?? 'reference';
$opts = [];
foreach (array_slice($argv, 3) as $kv) { [$k, $v] = explode('=', $kv, 2); $opts[$k] = $v; }
$host = fn($e) => $e instanceof Tensor ? $e : $e->compute();
$flat = function ($t) { $t = $t instanceof Tensor ? $t : $t->compute(); $t = $t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()); $a = [$t->toArray()]; $o = []; array_walk_recursive($a, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$diff = function ($a, $b) use ($flat) { $m = 0.0; $s = 0.0; foreach (array_map(null, $flat($a), $flat($b)) as [$p, $q]) { $m = \max($m, \abs($p - $q)); $s = \max($s, \abs($q)); } return [$m, $m / \max($s, 1e-300)]; };
$project = new Skein\Project(backend: $backend, options: $opts);   // where the comparison runs
$run = fn(Graph $g, array $in = []) => array_combine(array_keys($g->outputs), $project->compute($g, $in));
$dt = $ref['true_y']->dtype;
$rtol = (float)$host($ref['rtol'])->toArray(); $atol = (float)$host($ref['atol'])->toArray();
$ts = $flat($ref['t']);
$bt = $flat($ref['batch_t']);

/* 1. the true dynamics over the whole interval */
$Am = new Cast(Buffer::fromString(pack('e*', -0.1, 2.0, -2.0, -0.1))->view(DType::Float64, [2, 2]), $dt);
$y0 = new Cast(Buffer::fromString(pack('e*', 2.0, 0.0))->view(DType::Float64, [1, 2]), $dt);
[$traj, $steps] = dopri5(fn($t, $y) => new MatMul($y * $y * $y, $Am), $y0, $ts, $rtol, $atol, 2000);
$t0 = microtime(true);
$r = $run(new Graph(['y' => new Reshape($traj, [count($ts), 2]), 'n' => $steps]));
$tt = microtime(true) - $t0;
[$m, $rel] = $diff($r['y'], $ref['true_y']);
printf("1. the spiral, t in [0, 25], %d outputs: %d steps; max |y - torchdiffeq| %.3g (%.3g of max |y|); %.1f ms (torchdiffeq %.1f ms)\n", count($ts), $flat($r['n'])[0], $m, $rel, $tt * 1e3, $flat($ref['time_true'])[0] * 1e3);

/* the model: f(y) = tanh(y^3 W1 + b1) W2 + b2; a batch: y0 [B, 2] = true_y[idx], the targets [T, B, 2] = true_y[idx + k] */
$P = [];
foreach (['W1', 'b1', 'W2', 'b2'] as $k) $P[$k] = new Input($k, $dt, $ref["init_$k"]->shape->toArray());
$idx = new Input('idx', DType::Int64, [20]);
$trueY = $host($ref['true_y']);
$by0 = new Take($trueY, $idx, 0);
$targets = new Concat(array_map(fn($k) => new Reshape(new Take($trueY, $idx + $k, 0), [1, 20, 2]), range(0, count($bt) - 1)), 0);
[$pred, $nsteps] = dopri5(fn($t, $y) => new MatMul(new Tanh(new MatMul($y * $y * $y, $P['W1']) + $P['b1']), $P['W2']) + $P['b2'], $by0, $bt, $rtol, $atol, 200);
$loss = new Mean(new Abs($pred - $targets));

/* 2. one batch at the initial weights */
$idxAll = $host($ref['idx']);
$batch = fn(int $i) => ['idx' => (new Reshape(new Slice($idxAll, [[$i, $i + 1]]), [20]))->compute()];
$init = [];
foreach ($P as $k => $_) $init[$k] = $host($ref["init_$k"]);
$g = Skein\grad($loss, $P);
$G = new Graph(['pred' => $pred, 'loss' => $loss, 'n' => $nsteps] + array_combine(array_map(fn($k) => "g$k", array_keys($g)), array_values($g)));
$t0 = microtime(true);
$r = $run($G, $init + $batch(0));
$tg = microtime(true) - $t0;
[$m, $rel] = $diff($r['pred'], $ref['bp_pred']);
printf("2. a batch at the initial weights: %d steps; trajectory max diff %.3g (%.3g relative); loss %.12f (torchdiffeq %.12f)\n", $flat($r['n'])[0], $m, $rel, $flat($r['loss'])[0], $flat($ref['bp_loss'])[0]);
foreach (['W1', 'b1', 'W2', 'b2'] as $k) {
    [$m, $rel] = $diff($r["g$k"], $ref["bp_g$k"]);
    [$ma, $rela] = $diff($r["g$k"], $ref["adj_g$k"]);
    printf("   d loss / d %s: %.3g relative to torchdiffeq's backpropagation (%.3g to its adjoint)\n", $k, $rel, $rela);
}
printf("   forward and backward %.1f ms (first run: plans made)\n", $tg * 1e3);

/* 3. training */
$iters = count($flat($ref['train_loss']));
$opt = new AdamW(lr: 1e-3, weightDecay: 0.0);
$step = $opt->graph($loss, $P);
$opt->project = $project;
$values = [];
foreach ($init as $k => $v) $values[$k] = (new Contiguous($v))->compute();
$state = $opt->state($values);
$losses = [];
$t0 = microtime(true);
for ($i = 0; $i < $iters; $i++) {
    if ($i === 1) $t1 = microtime(true);
    $losses[] = $opt->step($step, $values, $state, $i + 1, $batch($i))->value;
}
$t2 = microtime(true);
$tl = $flat($ref['train_loss']);
$worst = 0.0;
foreach ($losses as $i => $l) $worst = \max($worst, \abs($l - $tl[$i]) / \abs($tl[$i]));
printf("3. %d training iterations: loss %.6f -> %.6f (torchdiffeq %.6f -> %.6f), the losses within %.3g of torchdiffeq's\n", $iters, $losses[0], end($losses), $tl[0], end($tl), $worst);
foreach (['W1', 'b1', 'W2', 'b2'] as $k) { [$m, $rel] = $diff($values[$k], $ref["train_$k"]); printf("   %s after training: %.3g relative\n", $k, $rel); }
printf("   %.1f ms an iteration after the first (the first %.0f ms: plans made); torchdiffeq %.1f ms\n", ($t2 - $t1) / max(1, $iters - 1) * 1e3, ($t1 - $t0) * 1e3, $flat($ref['time_train'])[0] / $iters * 1e3);
