<?php
/**
 * A small convolutional network that tells images of horizontal stripes from images of vertical stripes, built from layer objects (PyTorch's
 * shape). Each layer owns its weights; batch normalisation and dropout behave differently in training and afterwards (train(), eval()).
 * examples/train_cnn_explained.php is the same network as plain functions: what the layers do underneath.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_cnn.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use Skein\nn\{Layer, Conv2d, BatchNorm2d, MaxPool2d, AvgPool2d, Flatten, Dropout, Linear};
use Skein\train\{AdamW, Trainer};
use function Skein\{cross_entropy, relu, seed};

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

// the network: its layers are its properties (their weights are named after them: conv1.weight, bn1.running_mean, ...)
final class Net extends Layer
{
    public Conv2d $conv1, $conv2;
    public BatchNorm2d $bn1;
    public MaxPool2d $pool;
    public AvgPool2d $gap;
    public Flatten $flat;
    public Dropout $drop;
    public Linear $fc;

    public function __construct()
    {
        $this->conv1 = new Conv2d(1, 8, 3, padding: 1);
        $this->bn1 = new BatchNorm2d(8);
        $this->pool = new MaxPool2d(2);
        $this->conv2 = new Conv2d(8, 16, 3, padding: 1);
        $this->gap = new AvgPool2d(4);
        $this->flat = new Flatten();
        $this->drop = new Dropout(0.2);
        $this->fc = new Linear(16, 2);
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        $h = $this->pool(relu($this->bn1($this->conv1($x))));   // [N, 8, 4, 4]
        $h = $this->flat($this->gap(relu($this->conv2($h))));   // [N, 16]
        return $this->fc($this->drop($h));                       // [N, 2]
    }
}

seed(1);   // the starting weights and the dropout masks: the same on every run (torch.manual_seed)
$net = new Net();
$train = new Trainer($net, loss: fn(array $b) => cross_entropy($net($b['images']), $b['labels']), optimizer: new AdamW(lr: 0.01));
for ($step = 1; $step <= 60; $step++) {
    $loss = $train->step($batch);
    if ($step % 20 === 0) printf("step %2d: loss %.4f\n", $step, $loss);
}

// not training: batch norm with its running statistics, no dropout
$scores = $net->eval()($batch['images'])->compute()->toArray();
$right = 0;
foreach ($labels as $i => $label) $right += (int)(($scores[$i][1] > $scores[$i][0]) === ($label === 1));
printf("accuracy: %d of 64\n", $right);
