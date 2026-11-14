<?php
/**
 * examples/train_cnn.php with nothing hidden: the same network as plain functions of a dictionary of weights, what the layer objects do
 * underneath. The weights and batch norm's running statistics are named values; the function gets them, the batch, and whether it trains, and
 * returns the scores and batch norm's new statistics (the step writes those over the old ones). Batch norm uses the batch's statistics while
 * training and its running ones afterwards; dropout is on while training and off afterwards.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_cnn_explained.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\{Buffer, DType};
use Skein\train\{AdamW, Model, Rng, Trainer};
use function Skein\{cross_entropy, relu, reshape};
use function Skein\nn\{conv2d, batch_norm, max_pool2d, avg_pool2d, dropout, linear};
use Skein\nn\init;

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

// the weights, initialised as PyTorch's layers are (seeded); batch norm's running statistics are buffers: kept, not trained
$rng = new Rng(seed: 1);
$v = $buffers = [];
[$v['conv1.weight'], $v['conv1.bias']] = init\conv2d(1, 8, 3, $rng);
[$v['bn1.weight'], $v['bn1.bias'], $buffers['bn1.mean'], $buffers['bn1.var']] = init\batch_norm(8);
[$v['conv2.weight'], $v['conv2.bias']] = init\conv2d(8, 16, 3, $rng);
[$v['fc.weight'], $v['fc.bias']] = init\linear(16, 2, $rng);

// the model: weights and buffers ($p), a batch ($b), and whether it trains
$dropoutRng = new Rng(seed: 2);
$cnn = function (array $p, array $b, bool $training) use ($dropoutRng) {
    $h = conv2d($b['images'], $p['conv1.weight'], $p['conv1.bias'], padding: 1);                                   // [N, 8, 8, 8]
    [$h, $mean, $var] = batch_norm($h, $p['bn1.mean'], $p['bn1.var'], $p['bn1.weight'], $p['bn1.bias'], $training);
    $h = max_pool2d(relu($h), 2);                                                                                   // [N, 8, 4, 4]
    $h = relu(conv2d($h, $p['conv2.weight'], $p['conv2.bias'], padding: 1));                                     // [N, 16, 4, 4]
    $h = reshape(avg_pool2d($h, 4), [$h->shape[0], 16]);                                                            // [N, 16]
    $h = dropout($h, 0.2, $dropoutRng, $training);
    return ['scores' => linear($h, $p['fc.weight'], $p['fc.bias']), 'buffers' => ['bn1.mean' => $mean, 'bn1.var' => $var]];
};
$model = new Model($v, $cnn, $buffers, rng: $dropoutRng);

$train = new Trainer($model, loss: fn(array $out, array $b) => cross_entropy($out['scores'], $b['labels']), optimizer: new AdamW(lr: 0.01));
for ($step = 1; $step <= 60; $step++) {
    $loss = $train->step($batch);
    if ($step % 20 === 0) printf("step %2d: loss %.4f\n", $step, $loss);
}

// not training: batch norm with its running statistics, no dropout
$scores = $model->run(['images' => $batch['images']])['scores']->toArray();
$right = 0;
foreach ($labels as $i => $label) $right += (int)(($scores[$i][1] > $scores[$i][0]) === ($label === 1));
printf("accuracy: %d of 64\n", $right);
