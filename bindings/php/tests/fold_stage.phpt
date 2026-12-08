--TEST--
(ternary round 8) folding in a placed graph's stage: the parts of weights only that a stage's decompositions make (an rms_norm's 1 + weight, decomposed in a stage on the reference backend) are folded into weights of their own, as on one device, one tensor per value (two rms_norms of one weight: one tensor), counted with the stage's weights (the folded tensor in place of the weight it replaced: not both, not once per use), whatever its size; the values are those of the graph on one device
--SKIPIF--
<?php if (!extension_loaded('skein') || getenv('SKEIN_NO_FOLD')) die('skip'); ?>
--ENV--
SKEIN_FOLD_CACHE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input, RmsNorm};

$p = new Skein\Project(backend: 'reference', options: ['devices' => ['reference:cpu' => '1G']]);
foreach ([4, 150000] as $n) {   // (150000: 1.2 MB of weight)
    $w = Tensor::fromArray(array_map(fn($i) => ($i % 7) / 4 - 0.5, range(0, $n - 1)), DType::Float64);
    $w = $w->buffer->readOnly()->view(DType::Float64, [$n]);   // a weight as a model file maps it
    $x = new Input('x', DType::Float64, [2, $n]);
    $x2 = new Input('x2', DType::Float64, [2, $n]);
    $g = new Graph(['y' => new RmsNorm($x, $w, offset: true), 'z' => new RmsNorm($x2, $w, offset: true)]);
    $in = ['x' => Tensor::fromArray([array_map(fn($i) => ($i % 5) - 2.0, range(0, $n - 1)), array_map(fn($i) => ($i % 3) - 0.5, range(0, $n - 1))], DType::Float64),
        'x2' => Tensor::fromArray([array_map(fn($i) => ($i % 9) - 4.0, range(0, $n - 1)), array_map(fn($i) => ($i % 4) + 0.5, range(0, $n - 1))], DType::Float64)];
    $before = $p->stats($g)['fold_evaluations'];
    $y = $p->compute($g, $in);
    $ran = $p->placement($g, $in)['ran'][0];
    echo "$n: parts folded in the stage: ", $p->stats($g)['fold_evaluations'] - $before, ", own tensors: {$ran['own_tensors']}, weights: ",
        $ran['weights'] === 8 * $n ? 'the weight\'s bytes' : $ran['weights'], ', ', $ran['named'][0], "\n";
    $ref = (new Skein\Project(backend: 'reference'))->compute($g, $in);
    var_dump($y[0]->jsonSerialize() === $ref[0]->jsonSerialize() && $y[1]->jsonSerialize() === $ref[1]->jsonSerialize());
}
?>
--EXPECT--
4: parts folded in the stage: 1, own tensors: 1, weights: the weight's bytes, rms_norm: decomposed (the backend claims no operations)
bool(true)
150000: parts folded in the stage: 1, own tensors: 1, weights: the weight's bytes, rms_norm: decomposed (the backend claims no operations)
bool(true)
