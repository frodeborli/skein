<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Train a tiny Llama (tests/data/llama-tiny: 2 layers, 64 wide) to repeat a short sequence of tokens.
 *
 * The Trainer decides where the training runs (every device it finds), in which number format (measured per device) and with which supporting
 * machinery (weights kept in Float32, loss scaling for Float16); examples/train_explained.php builds the same training step by hand.
 *
 *   SKEIN_PLUGIN_PATH=.../libskein-backend-ggml.so php -d extension=... examples/train_tiny.php [steps = 40]
 */
require __DIR__ . '/../vendor/autoload.php';

use Skein\train\{AdamW, Schedule, Trainer};
use function Skein\text\next_token_batch;
use Skein\CrossEntropy;

$steps = (int)($argv[1] ?? 40);
$model = Skein\models\load(__DIR__ . '/../tests/data/llama-tiny');

// The loss compares the model's prediction at each position with the token that really comes next.
$loss = fn($out, $batch) => new CrossEntropy($out['logits'], $batch['targets']);
$train = new Trainer($model,
    loss: $loss,
    optimizer: new AdamW(lr: 1e-2, weightDecay: 1e-2, clipNorm: 1.0),
    schedule: Schedule::warmupCosine(lr: 1e-2, warmup: 3, steps: $steps));

// One batch: the input tokens and, shifted by one, the tokens the model should predict.
$batch = next_token_batch([5, 17, 3, 42, 8, 99, 1, 23, 5, 17, 3, 42, 8, 99, 1, 23]);
for ($k = 1; $k <= $steps; $k++) {
    $l = $train->step($batch)->value;
    if ($k === 1 || $k % 10 === 0) printf("step %3d  loss %.4f\n", $k, $l);
}
printf("trained in %s on %s\n", $train->precision->name, implode(', ', $train->devices()));

// Save, and later continue from the saved state (the loss is code, so it is given again).
$dir = sys_get_temp_dir() . '/train_tiny-' . getmypid();
$train->save($dir);
$again = Trainer::resume($dir, loss: $loss);
printf("resumed at step %d: loss %.4f\n", $again->steps, $again->step($batch)->value);
array_map('unlink', glob("$dir/*"));
rmdir($dir);
