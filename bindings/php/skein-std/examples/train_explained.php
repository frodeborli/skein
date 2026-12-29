<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * The same training as examples/train_tiny.php, without the Trainer: every part it chooses for you, written out, with what each one is for.
 *
 *   SKEIN_PLUGIN_PATH=.../libskein-backend-ggml.so php -d extension=... examples/train_explained.php [steps = 40]
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\DType;
use Skein\train\{AdamW, LossScaler, Schedule};
use function Skein\text\next_token_batch;
use function Skein\train\training_precision;
use Skein\CrossEntropy;

$steps = (int)($argv[1] ?? 40);

// 1. Where to run. One backend and device here: the first ggml device if there is one (the Trainer uses all of them, placed by the planner).
$ggml = Skein\backends()['ggml'] ?? [];
[$backend, $options] = $ggml ? ['ggml', ['device' => $ggml[0]]] : ['reference', []];

// 2. Which number format the model computes in. training_precision() measures the device: BFloat16 if it has fast BFloat16 products, else
//    Float16 if that is faster than Float32, else Float32. Narrow formats are faster but round more.
$dtype = $backend === 'reference' ? DType::Float32 : training_precision($backend, $options)['dtype'];

// 3. The model, as a trainable copy: its weights become values that each step overwrites (instead of constants baked into the graph). When it
//    computes in a narrow format the weights are still kept in Float32 ("master weights"): small updates would round away in 16 bits.
$model = Skein\models\load(__DIR__ . '/../tests/data/llama-tiny')->trainable($dtype);
$weights = $model->parameters();   // name => tensor, updated in place by every step

// 4. The loss as an expression: run the model on 15 tokens, compare each position's prediction with the token that follows.
$batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23]);
$forward = $model->forward(15);   // a graph: input 'tokens' [15], output 'logits' [15, vocabulary]
$targets = new Skein\Input('targets', DType::Int64, [15]);
$loss = new CrossEntropy($forward->outputs['logits'], $targets);

// 5. The optimizer turns gradients into weight changes. AdamW keeps two running averages per weight (its "state", as big as the weights
//    together), shrinks weights a little each step (weightDecay) and scales the gradients down when their total size exceeds clipNorm.
$opt = new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0);

// 6. Float16 has a small range: tiny gradients become 0. A loss scaler multiplies the loss before the gradients are taken and divides them after;
//    when a step overflows it is skipped and the scale halved, and every 2000 good steps it doubles.
if ($dtype === DType::Float16) $opt->lossScaler = new LossScaler();

// 7. One graph does the whole step: the forward pass, the gradients of the loss by every weight (automatic differentiation), and the
//    optimizer's update. The weights, the optimizer state and the hyperparameters are its inputs, so the one compiled plan serves every step.
$opt->project = new Skein\Project(backend: $backend, options: $options);   // where the steps run
$step = $opt->graph($loss, $model->parameterInputs());
$state = $opt->state($weights);   // the running averages, zeros at first

// 8. The learning rate per step: up from 0 over 3 steps, then down along half a cosine.
$schedule = Schedule::warmupCosine(lr: 1e-2, warmup: 3, steps: $steps);

for ($k = 1; $k <= $steps; $k++) {
    $opt->lr = $schedule->lr($k - 1);
    // runs the graph: reads the weights and state, writes the new ones into the same tensors, returns the loss before the update.
    // $k is the step number: Adam corrects its averages for starting at zero by it.
    $l = $opt->step($step, $weights, $state, $k, $batch)->value;
    if ($k === 1 || $k % 10 === 0) printf("step %3d  loss %.4f\n", $k, $l);
}
printf("trained in %s on %s%s\n", $dtype->name, $options['device'] ?? $backend,
    $opt->lossScaler ? sprintf(' (loss scale %g, %d steps skipped)', $opt->lossScaler->scale, $opt->lossScaler->skipped) : '');

// 9. Saving: the weights, the optimizer state and the step number (Skein\train\Checkpoint::load reads it back).
$file = sys_get_temp_dir() . '/train_explained-' . getmypid() . '.safetensors';
Skein\train\Checkpoint::save($weights, $file, $steps, $state, null, $opt);
printf("saved %d weights and %d state tensors (%.1f MB)\n", count($weights), count($state), filesize($file) / 1e6);
unlink($file);
