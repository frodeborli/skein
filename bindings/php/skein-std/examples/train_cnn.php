<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * A small convolutional network that tells images of horizontal stripes from images of vertical stripes, built from layers: each layer is an
 * Expression built with its own Parameters, on the one before (docs/design/expressions.md). The network is itself an Expression, a class that
 * keeps its layers in properties; the properties name its Parameters as PyTorch's state_dict does (conv1.weight, bn1.running_mean, ...). Batch
 * normalisation and dropout behave differently in training: they read the Input 'training', false unless given, which the Trainer's steps fill
 * with true.
 * examples/train_cnn_explained.php is the same network written with Parameters and functions: what the layers do underneath.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_cnn.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\{Expression, Input};
use Skein\nn\{Conv2d, BatchNorm2d, MaxPool2d, AvgPool2d, Flatten, Dropout, Linear};
use Skein\train\{AdamW, Trainer};
use function Skein\seed;
use function Skein\nn\state_dict;
use Skein\{CrossEntropy, Relu};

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

// the network: an Expression built on its input, of layers named as PyTorch would name them
final class Net extends Expression
{
    public readonly Conv2d $conv1, $conv2;
    public readonly BatchNorm2d $bn1;
    public readonly Linear $fc;

    public function __construct(Expression $images)
    {
        $this->conv1 = new Conv2d(1, 8, 3, $images, padding: 1);       // [N, 8, 8, 8]
        $this->bn1 = new BatchNorm2d(8, $this->conv1);
        $h = new MaxPool2d(2, new Relu($this->bn1));                    // [N, 8, 4, 4]
        $this->conv2 = new Conv2d(8, 16, 3, $h, padding: 1);            // [N, 16, 4, 4]
        $h = new Flatten(new AvgPool2d(4, new Relu($this->conv2)));     // [N, 16]
        $this->fc = new Linear(16, 2, new Dropout(0.2, $h));            // [N, 2]
        parent::__construct($this->fc);
    }
}

seed(1);   // the starting weights and the dropout masks: the same on every run (torch.manual_seed)
$net = new Net(new Input('images', DType::Float32, [64, 1, 8, 8]));
$train = new Trainer($net, loss: fn($scores, $b) => new CrossEntropy($scores, $b['labels']), optimizer: new AdamW(lr: 0.01));
for ($step = 1; $step <= 60; $step++) {
    $loss = $train->step($batch);   // 'images' fills the network's hole, 'labels' is the loss's
    if ($step % 20 === 0) printf("step %2d: loss %.4f\n", $step, $loss->value);
}

// not training: batch norm with its running statistics, no dropout
$scores = $net->compute(['images' => $batch['images']])->toArray();
$right = 0;
foreach ($labels as $i => $label) $right += (int)(($scores[$i][1] > $scores[$i][0]) === ($label === 1));
printf("accuracy: %d of 64\n", $right);
printf("its Parameters: %s\n", implode(', ', array_keys(state_dict($net))));
