<?php
/**
 * A first training: a small neural network that tells two interleaving half circles apart (scikit-learn's two moons). The model is a plain function
 * of its weights; the Trainer runs it on the devices it finds, takes the gradients and updates the weights.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_classifier.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Skein\Graph;
use Skein\train\{AdamW, Model, Rng, Trainer};
use function Skein\{cross_entropy, tanh};
use function Skein\data\two_moons;
use function Skein\nn\linear;

$data = two_moons(n: 200, noise: 0.1, seed: 1);          // 'points' [200, 2], 'labels' [200] (0 or 1)

// the weights: three linear layers, 2 -> 16 -> 16 -> 2, initialised as PyTorch's nn.Linear is (seeded)
$rng = new Rng(seed: 7);
$values = [];
foreach (['l1' => [2, 16], 'l2' => [16, 16], 'l3' => [16, 2]] as $name => [$in, $out]) {
    [$values["$name.weight"], $values["$name.bias"]] = Skein\nn\init\linear($in, $out, $rng);
}

// the model: the weights ($p) and a batch ($b) in, a score per class out
$model = new Model($values, fn(array $p, array $b) => ['scores' =>
    linear(tanh(linear(tanh(linear($b['points'], $p['l1.weight'], $p['l1.bias'])), $p['l2.weight'], $p['l2.bias'])), $p['l3.weight'], $p['l3.bias'])]);

$train = new Trainer($model,
    loss: fn(array $out, array $b) => cross_entropy($out['scores'], $b['labels']),   // how wrong the scores are: what training makes smaller
    optimizer: new AdamW(lr: 0.05));

for ($step = 1; $step <= 300; $step++) {
    $loss = $train->step($data);                           // the whole dataset is one batch here
    if ($step % 50 === 0) printf("step %3d: loss %.4f\n", $step, $loss);
}

// how many points the trained model puts on the right moon
$scores = (new Graph($model->outputs(['points' => new Skein\Input('points', Buffers\DType::Float32, [200, 2])])))
    ->compute($model->values + ['points' => $data['points']])[0]->toArray();
$right = 0;
foreach ($data['labels']->toArray() as $i => $label) $right += (int)(($scores[$i][1] > $scores[$i][0]) === ($label === 1));
printf("accuracy: %d of 200\n", $right);
