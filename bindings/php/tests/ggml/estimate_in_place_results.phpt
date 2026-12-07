--TEST--
placement (widen round 10): a result written into the memory of an input (computeInto() with a state as its own destination, as an optimizer's
step writes its new weights and moments) is no state of the caller's beyond the input (the graph still makes it: its activations). It was
counted as state too: Qwen3-0.6B's checkpointed AdamW step at 2048 tokens was estimated at 31 GB on the 3090 alone (9 GB of new weights and moments
twice) and placed over the card and the CPU instead. A run whose results go elsewhere still counts them
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Graph, Input, Project, Reshape, Sin};
$N = 2048;
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$det = fn($f) => $p->compute(new Reshape(new Sin(new Arange(0, $N * $N, 1, DType::Float32) * $f), [$N, $N]));   // (on ggml-cpu, the stage's device)
$graph = function () use ($N) {
    $w = new Input('w', DType::Float32, [$N, $N]);
    $m = new Input('m', DType::Float32, [$N, $N]);
    $m2 = $m * 0.9 + $w * 0.1;
    return new Graph(['w' => $w - $m2 * 0.01, 'm' => $m2]);
};
$mb = $N * $N * 4;
// in place: the new w and m into the tensors of w and m
$v = ['w' => $det(0.37), 'm' => $det(0.11)];
$w0 = $v['w'][3][5]; $m0 = $v['m'][3][5];
$g = $graph();
$p->computeInto($g, ['w' => $v['w'], 'm' => $v['m']], $v);
$m1 = $m0 * 0.9 + $w0 * 0.1;
echo abs($v['m'][3][5] - $m1) < 1e-5 && abs($v['w'][3][5] - ($w0 - $m1 * 0.01)) < 1e-5 ? "updated in place\n" : "wrong values\n";
$s = $p->placement($g, $v)['stages'][0];
printf("in place: state %d inputs\n", round($s['state'] / $mb));
// elsewhere: fresh results (the inputs are not their destinations)
$g2 = $graph();
$u = ['w' => $det(0.37), 'm' => $det(0.11)];
$p->compute($g2, $u);
$s2 = $p->placement($g2, $u)['stages'][0];
printf("elsewhere: state %d (inputs and results)\n", round($s2['state'] / $mb));
?>
--EXPECT--
updated in place
in place: state 2 inputs
elsewhere: state 4 (inputs and results)
