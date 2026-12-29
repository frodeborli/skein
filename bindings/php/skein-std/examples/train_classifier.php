<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * A first training: a small neural network that tells two interleaving half circles apart (scikit-learn's two moons). The network is layers
 * built on each other: an Expression of the hole 'points' and the layers' Parameters (docs/glossary.md). The Trainer finds the Parameters,
 * runs the network on the devices it finds, takes the gradients and updates them.
 *
 *   php -d extension=buffers.so -d extension=skein.so examples/train_classifier.php
 */
require __DIR__ . '/../vendor/autoload.php';

use Skein\nn\Linear;
use Skein\train\{AdamW, Rng, Trainer};
use function Skein\data\two_moons;
use Skein\{CrossEntropy, Tanh};

$data = two_moons(n: 200, noise: 0.1, seed: 1);          // 'points' [200, 2], 'labels' [200] (0 or 1)

// three linear layers, 2 -> 16 -> 16 -> 2, initialised as PyTorch's nn.Linear is (seeded); a score per class out
$rng = new Rng(seed: 7);
$h = new Linear(2, 16, 'points', rng: $rng, name: 'l1');  // its hole: 'points' [any, 2]
$h = new Linear(16, 16, new Tanh($h), rng: $rng, name: 'l2');
$scores = new Linear(16, 2, new Tanh($h), rng: $rng, name: 'l3');

$train = new Trainer($scores,
    loss: fn($scores, array $b) => new CrossEntropy($scores, $b['labels']),   // how wrong the scores are: what training makes smaller
    optimizer: new AdamW(lr: 0.05));

for ($step = 1; $step <= 300; $step++) {
    $loss = $train->step($data);                           // the whole dataset is one batch here: 'points' fills the hole, 'labels' the loss's
    if ($step % 50 === 0) printf("step %3d: loss %.4f\n", $step, $loss->value);
}

// how many points the trained network puts on the right moon
$out = $scores->compute(['points' => $data['points']])->toArray();
$right = 0;
foreach ($data['labels']->toArray() as $i => $label) $right += (int)(($out[$i][1] > $out[$i][0]) === ($label === 1));
printf("accuracy: %d of 200\n", $right);
