--TEST--
placement (widen round 6): BFloat16 weights widened to Float32 for the products of a training step (the forward's permuted weights, the
backward's weights as they are) count as the weights themselves, once: a product reads the narrow weight (or a transposed copy for the run).
Counted at each widening's and each permute's size, LoRA's frozen BFloat16 base of Llama 3.2 1B was 9.67 GB of weights for a model of 2.47 GB
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip the ggml plugin\'s CPU is not loaded'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Permute, Cast, Sum, Mul};
use function Skein\grad;
$w = []; $bytes = 0;
foreach ([[256, 512], [512, 256], [128, 512]] as $k => [$o, $i]) {
    $w[$k] = Buffer::fromString(str_repeat("\x3f\x80", $o * $i))->view(DType::BFloat16, [$o, $i]);   /* (1.0 in BFloat16) */
    $bytes += $o * $i * 2;
}
$x = new Input('x', DType::Float32, [64, 512]);
$h = new MatMul($x, new Permute(new Cast($w[0], DType::Float32), [1, 0]));    /* [64, 256] */
$h = new MatMul($h, new Permute(new Cast($w[1], DType::Float32), [1, 0]));    /* [64, 512] */
$y = new MatMul($h, new Permute(new Cast($w[2], DType::Float32), [1, 0]));    /* [64, 128] */
$loss = new Sum(new Mul($y, $y));
$g = new Graph(['loss' => $loss, 'dx' => grad($loss, [$x])[0]]);
$p = (new Skein\Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->placement($g);
$st = $p['stages'][0];
echo 'weights ', $st['weights'] === $bytes ? 'the BFloat16 weights' : $st['weights'] . " bytes (the weights: $bytes)", "\n";
?>
--EXPECT--
weights the BFloat16 weights
