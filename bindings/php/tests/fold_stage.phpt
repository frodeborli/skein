--TEST--
(ternary round 6) folding in a placed graph's stage: the parts of only weights and constants that a stage's decompositions make (an rms_norm's 1 + weight, decomposed in a stage on the reference backend) are folded into weights of their own, as on one device; the values are those of the graph on one device. Only small parts (at most 1 MiB): a weight-sized one would be a copy of the weight held besides it, outside the project's weights and its estimates (skein-std's qwen2.5-0.5b counted 3.70 GB of weights for 1.84)
--SKIPIF--
<?php if (!extension_loaded('skein') || getenv('SKEIN_NO_FOLD')) die('skip'); ?>
--ENV--
SKEIN_FOLD_CACHE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input, RmsNorm};

$w = Tensor::fromArray([0.5, -0.25, 1.5, 2.0], DType::Float64);
$w = $w->buffer->readOnly()->view(DType::Float64, [4]);   // a weight as a model file maps it
$g = new Graph(['y' => new RmsNorm(new Input('x', DType::Float64, [2, 4]), $w, offset: true)]);
$in = ['x' => Tensor::fromArray([[1, 2, 3, 4], [-1, 0.5, 2, -3]], DType::Float64)];
$p = new Skein\Project(backend: 'reference', options: ['devices' => ['reference:cpu' => '1G']]);
$before = $p->stats($g)['fold_evaluations'];
$y = $p->compute($g, $in)[0];
echo 'parts folded in the stage: ', $p->stats($g)['fold_evaluations'] - $before, "\n";
echo 'stage: ', json_encode($p->placement($g, $in)['ran'][0]['named'] ?? null), "\n";
$ref = (new Skein\Project(backend: 'reference'))->compute($g, $in)[0];
var_dump($y->jsonSerialize() === $ref->jsonSerialize());

$n = 150000;   // 1.2 MB of weight: its 1 + weight is not folded in the stage
$w = Tensor::fromArray(array_map(fn($i) => ($i % 7) / 4 - 0.5, range(0, $n - 1)), DType::Float64);
$w = $w->buffer->readOnly()->view(DType::Float64, [$n]);
$g = new Graph(['y' => new RmsNorm(new Input('x', DType::Float64, [1, $n]), $w, offset: true)]);
$in = ['x' => Tensor::fromArray([array_map(fn($i) => ($i % 5) - 2.0, range(0, $n - 1))], DType::Float64)];
$before = $p->stats($g)['fold_evaluations'];
$y = $p->compute($g, $in)[0];
echo 'parts folded in the stage (a 1.2 MB weight): ', $p->stats($g)['fold_evaluations'] - $before, "\n";
$ref = (new Skein\Project(backend: 'reference'))->compute($g, $in)[0];
var_dump($y->jsonSerialize() === $ref->jsonSerialize());
?>
--EXPECT--
parts folded in the stage: 1
stage: ["rms_norm: decomposed (the backend claims no operations)"]
bool(true)
parts folded in the stage (a 1.2 MB weight): 0
bool(true)
