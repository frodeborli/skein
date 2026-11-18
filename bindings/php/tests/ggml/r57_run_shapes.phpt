--TEST--
ggml: the shapes of a run that do not fit an operation are an exception, as on the reference (regression, round 57: cross_entropy() of logits [4, 2] against 2 targets, both of unknown length, reached ggml's reshape, which aborted the process; the fuzzer's Trainer::step() with labels of another count)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, CrossEntropy};

$s = new Input('s', DType::Float32, [null, 2]);
$l = new Input('l', DType::Int64, [null]);
$in = ['s' => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6, 7, 8))->view(DType::Float32, [4, 2]), 'l' => Buffer::fromString(pack('q*', 0, 1))->view(DType::Int64, [2])];
$a = new Input('a', DType::Float32, [null]);
$b = new Input('b', DType::Float32, [null]);
$ab = ['a' => Buffer::fromString(pack('g*', 1, 2, 3))->view(DType::Float32, [3]), 'b' => Buffer::fromString(pack('g*', 1, 2))->view(DType::Float32, [2])];
foreach (['ggml', 'ggml:ggml-cpu:0'] as $t) {
    foreach ([[new CrossEntropy($s, $l), $in], [new Add($a, $b), $ab]] as [$e, $vals]) {
        $g = new Graph([$e]);
        $p = $t === 'ggml' ? new Project(backend: 'ggml') : new Project(backend: 'ggml', options: ['devices' => [$t]]);
        try { $p->compute($g, $vals); echo "$t: no exception\n"; } catch (ValueError $x) { echo "$t: ", $x->getMessage(), "\n"; }
    }
}
?>
--EXPECT--
ggml: cross_entropy(): the targets have the shape of the logits without their last axis (the classes)
ggml: Shapes [3] and [2] cannot be broadcast together
ggml:ggml-cpu:0: cross_entropy(): the targets have the shape of the logits without their last axis (the classes)
ggml:ggml-cpu:0: Shapes [3] and [2] cannot be broadcast together
