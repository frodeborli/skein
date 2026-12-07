--TEST--
(ternary round 6) folding in a placed graph's stage: the parts of only weights and constants that a stage's decompositions make (an rms_norm's 1 + weight, decomposed in a stage on the reference backend) are folded into weights of their own, as on one device; the values are those of the graph on one device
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
?>
--EXPECT--
parts folded in the stage: 1
stage: ["rms_norm: decomposed (the backend claims no operations)"]
bool(true)
