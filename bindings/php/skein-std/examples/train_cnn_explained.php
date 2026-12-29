<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * examples/train_cnn.php with nothing hidden: the same network written with Parameters and functions, what the layers do underneath. A Parameter
 * is numbers training may change (docs/design/expressions.md); the network is one Expression of them and of the holes 'images' and 'training'.
 * Batch norm's running statistics are Parameters that are not trained: their update is their next value, which the Trainer writes after each
 * step. Batch norm and dropout read the Input 'training': the Trainer's steps fill it with true, else it is false (its default). With the same
 * seed it prints what train_cnn.php prints.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_cnn_explained.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\{Input, Parameter};
use Skein\train\{AdamW, Rng, Trainer};
use function Skein\seed;
use Skein\nn\init;
use Skein\nn\functional\{Affine, AvgPool2d, BatchNorm, Conv2d, Dropout, MaxPool2d};
use Skein\{CrossEntropy, Relu, Reshape};

// the data: 64 grey 8x8 images, half with a bright row, half with a bright column, plus noise; label 0 or 1
$pixels = $labels = [];
mt_srand(3);
for ($n = 0; $n < 64; $n++) {
    $vertical = $n % 2;
    $line = mt_rand(1, 6);
    for ($y = 0; $y < 8; $y++) for ($x = 0; $x < 8; $x++) $pixels[] = (($vertical ? $x : $y) === $line ? 1.0 : 0.0) + mt_rand(-20, 20) / 100;
    $labels[] = $vertical;
}
$batch = [
    'images' => Buffer::fromString(pack('g*', ...$pixels))->view(DType::Float32, [64, 1, 8, 8]),
    'labels' => Buffer::fromString(pack('q*', ...$labels))->view(DType::Int64, [64]),
];

// the Parameters, initialised as PyTorch's layers are (seeded); batch norm's running statistics are not trained
seed(1);
$p = [];
foreach ([['conv1', init\conv2d_weights(1, 8, 3)], ['conv2', init\conv2d_weights(8, 16, 3)], ['fc', init\linear_weights(16, 2)]] as [$name, [$w, $b]]) {
    $p["$name.weight"] = new Parameter($w, "$name.weight");
    $p["$name.bias"] = new Parameter($b, "$name.bias");
}
[$w, $b, $mean, $var] = init\batch_norm_weights(8);
$p['bn1.weight'] = new Parameter($w, 'bn1.weight');
$p['bn1.bias'] = new Parameter($b, 'bn1.bias');
$p['bn1.running_mean'] = new Parameter($mean, 'bn1.running_mean', trainable: false);
$p['bn1.running_var'] = new Parameter($var, 'bn1.running_var', trainable: false);

// the network: one Expression of the holes 'images' and 'training' and the Parameters
$images = new Input('images', DType::Float32, [64, 1, 8, 8]);
$training = new Input('training', DType::Bool, [], default: false);   // (false unless given: the Trainer's steps give true)
$h = new Conv2d($images, $p['conv1.weight'], $p['conv1.bias'], padding: 1);                                        // [N, 8, 8, 8]
$bn = new BatchNorm($h, $p['bn1.running_mean'], $p['bn1.running_var'], $p['bn1.weight'], $p['bn1.bias'], $training);   // (training: the batch's statistics)
[$h, $p['bn1.running_mean']->update, $p['bn1.running_var']->update] = [$bn->y, $bn->mean, $bn->var];
$h = new MaxPool2d(new Relu($h), 2);                                                                                   // [N, 8, 4, 4]
$h = new Relu(new Conv2d($h, $p['conv2.weight'], $p['conv2.bias'], padding: 1));                                     // [N, 16, 4, 4]
$h = new Reshape(new AvgPool2d($h, 4), [64, 16]);                                                                      // [N, 16]
$h = new Dropout($h, 0.2, Rng::default(), $training);                                                               // (training: a mask)
$scores = new Affine($h, $p['fc.weight'], $p['fc.bias']);                                                           // [N, 2]

$train = new Trainer($scores, loss: fn($scores, $b) => new CrossEntropy($scores, $b['labels']), optimizer: new AdamW(lr: 0.01));
for ($step = 1; $step <= 60; $step++) {
    $loss = $train->step($batch);
    if ($step % 20 === 0) printf("step %2d: loss %.4f\n", $step, $loss->value);
}

// not training: batch norm with its running statistics, no dropout
$out = $scores->compute(['images' => $batch['images']])->toArray();
$right = 0;
foreach ($labels as $i => $label) $right += (int)(($out[$i][1] > $out[$i][0]) === ($label === 1));
printf("accuracy: %d of 64\n", $right);
