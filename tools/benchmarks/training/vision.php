<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* vision.php <resnet50|vitb16> <batch> <steps> [matmul precision]: a training step (AdamW, cross entropy over 1000 classes) of torchvision's ResNet-50 (v1.5:
 * the stride on the 3x3 convolution) or ViT-B/16 (224 px, 12 blocks of 768, 12 heads, MLP 3072, exact GELU; the patch embedding as the
 * reshape and product a 16x16 stride-16 convolution is), Float32 (an Expression computes in its Parameters' dtype), on ggml-cuda:0. Random
 * images and labels (fixed seed). Prints the first step's time, then images/s. The Trainer's default precision is 'high'; 'medium' is BF16
 * autocast (widen round 13). */
require getenv('SKEIN_STD') . '/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{Expression, Input, Parameter, Relu, Reshape, Permute, Concat, BroadcastTo, Slice, CrossEntropy};
use Skein\nn\{Conv2d, BatchNorm2d, MaxPool2d, AvgPool2d, Flatten, Linear, LayerNorm, TransformerBlock};
use Skein\train\{AdamW, Rng, Trainer};

final class Bottleneck extends Expression
{
    public Conv2d $conv1, $conv2, $conv3; public BatchNorm2d $bn1, $bn2, $bn3; public ?Conv2d $down = null; public ?BatchNorm2d $downbn = null;
    public function __construct(Expression $x, int $in, int $width, int $stride, string $n)
    {
        $this->conv1 = new Conv2d($in, $width, 1, $x, bias: false, name: "$n.conv1"); $this->bn1 = new BatchNorm2d($width, $this->conv1, name: "$n.bn1");
        $this->conv2 = new Conv2d($width, $width, 3, new Relu($this->bn1), stride: $stride, padding: 1, bias: false, name: "$n.conv2"); $this->bn2 = new BatchNorm2d($width, $this->conv2, name: "$n.bn2");
        $this->conv3 = new Conv2d($width, 4 * $width, 1, new Relu($this->bn2), bias: false, name: "$n.conv3"); $this->bn3 = new BatchNorm2d(4 * $width, $this->conv3, name: "$n.bn3");
        $id = $x;
        if ($stride !== 1 || $in !== 4 * $width) { $this->down = new Conv2d($in, 4 * $width, 1, $x, stride: $stride, bias: false, name: "$n.downsample.0"); $id = $this->downbn = new BatchNorm2d(4 * $width, $this->down, name: "$n.downsample.1"); }
        parent::__construct(new Relu($this->bn3 + $id));
    }
}
final class ResNet50 extends Expression
{
    public Conv2d $conv1; public BatchNorm2d $bn1; public array $blocks = []; public Linear $fc;
    public function __construct(Expression $x, int $n)
    {
        $this->conv1 = new Conv2d(3, 64, 7, $x, stride: 2, padding: 3, bias: false, name: 'conv1'); $this->bn1 = new BatchNorm2d(64, $this->conv1, name: 'bn1');
        $h = new MaxPool2d(3, new Relu($this->bn1), stride: 2, padding: 1);
        $in = 64;
        foreach ([[3, 64, 1], [4, 128, 2], [6, 256, 2], [3, 512, 2]] as $li => [$k, $w, $s])
            for ($i = 0; $i < $k; $i++) { $h = $this->blocks[] = new Bottleneck($h, $in, $w, $i === 0 ? $s : 1, 'layer' . ($li + 1) . ".$i"); $in = 4 * $w; }
        $this->fc = new Linear(2048, 1000, new Flatten(new AvgPool2d(7, $h)), name: 'fc');
        parent::__construct($this->fc);
    }
}
final class VitB16 extends Expression
{
    public Linear $embed, $head; public Parameter $cls, $pos; public LayerNorm $ln; public array $blocks = [];
    public function __construct(Expression $x, int $n)
    {
        $patches = new Reshape(new Permute(new Reshape($x, [$n, 3, 14, 16, 14, 16]), [0, 2, 4, 1, 3, 5]), [$n, 196, 768]);
        $this->embed = new Linear(768, 768, $patches, name: 'embed');
        $z = fn(array $s) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) * 0.02, range(1, array_product($s)))))->view(DType::Float32, $s);
        $this->cls = new Parameter($z([1, 1, 768]), 'cls'); $this->pos = new Parameter($z([1, 197, 768]), 'pos');
        $h = new Concat([new BroadcastTo($this->cls, [$n, 1, 768]), $this->embed], 1) + $this->pos;
        for ($i = 0; $i < 12; $i++) $h = $this->blocks[] = new TransformerBlock(768, 12, $h, hidden: 3072, activation: 'gelu', name: "blocks.$i");
        $this->ln = new LayerNorm(768, new Reshape(new Slice($h, [[null, null], [0, 1]]), [$n, 768]), name: 'ln');
        $this->head = new Linear(768, 1000, $this->ln, name: 'head');
        parent::__construct($this->head);
    }
}

[$_, $which, $n, $steps] = $argv; [$n, $steps] = [(int)$n, (int)$steps];
$settings = isset($argv[4]) ? ['matmulPrecision' => $argv[4]] : [];
Skein\seed(1);
mt_srand(1);
$img = Buffer::fromString(pack('g*', ...array_map(fn($i) => mt_rand() / mt_getrandmax() - 0.5, range(1, $n * 3 * 224 * 224))))->view(DType::Float32, [$n, 3, 224, 224]);
$lab = Buffer::fromString(pack('q*', ...array_map(fn($i) => mt_rand(0, 999), range(1, $n))))->view(DType::Int64, [$n]);
$x = new Input('images', DType::Float32, [$n, 3, 224, 224]);
$net = $which === 'resnet50' ? new ResNet50($x, $n) : new VitB16($x, $n);
$t = new Trainer($net, loss: fn($s, $b) => new CrossEntropy($s, $b['labels']), optimizer: new AdamW(lr: 1e-4), devices: ['ggml:ggml-cuda:0'], settings: $settings);
$batch = ['images' => $img, 'labels' => $lab];
$t0 = microtime(true); $l0 = $t->step($batch)->value; $first = microtime(true) - $t0;
for ($i = 0; $i < 2; $i++) $t->step($batch)->value;
$t0 = microtime(true);
for ($i = 0; $i < $steps; $i++) $l = $t->step($batch)->value;
$dt = microtime(true) - $t0;
printf("skein %s N=%d Float32: first step %.2f s (loss %.4f), %d steps %.3f s/step, %.1f images/s (loss %.4f)\n", $which, $n, $first, $l0, $steps, $dt / $steps, $n * $steps / $dt, $l);
