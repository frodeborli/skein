--TEST--
Backends with BUFFERS_GRAPH_BACKEND_CONST_PARAMS: plans are keyed by the captured tensors, which compile() sees and the plan keeps alive
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\{Add, Mul};

$x = new Input('x', DType::Float64, [2]);
$w1 = T(DType::Float64, [2], [1, 2]);
$w2 = T(DType::Float64, [2], [3, 4]);
$in = ['x' => T(DType::Float64, [2], [5, 6])];
// (the graphs stay alive: a plan lives as long as the graphs that use it (cleanup 12), so that plan is found again by a graph made while another of the
// same tensor is in use. Before, the context held every plan for the life of the process and a temporary graph found it again later: it also held
// the tensors a baking backend captured, and the device memory they were uploaded to)
$alive = [];
$run = function (Buffers\Tensor $w, string $backend = 'test') use ($x, $in, &$alive): int {
    $c0 = bgt_stats()['compiles'];
    $alive[] = $g = new Graph(['y' => new Add(new Mul($x, $w), 1)]);
    (new Skein\Project(backend: $backend))->compute($g, $in);
    return bgt_stats()['compiles'] - $c0;
};

// an ordinary backend: one plan for every tensor, the program does not offer the tensors
echo 'ordinary: ', $run($w1), $run($w2), $run($w1), ' params seen: ', bgt_stats()['params_seen'], "\n";
// a backend that bakes in the tensors: a plan per tensor, found again for the same tensor
echo 'const params: ', $run($w1, 'testc'), $run($w2, 'testc'), $run($w1, 'testc'), $run($w2, 'testc'), ' params seen: ', bgt_stats()['params_seen'], "\n";
// the plan keeps its tensor alive: the address cannot be taken by another tensor and find a stale plan
$g = new Graph(['y' => new Add(new Mul($x, T(DType::Float64, [2], [7, 8])), 1)]);
(new Skein\Project(backend: 'testc'))->compute($g, $in);
$before = bgt_stats()['compiles'];
unset($g);
gc_collect_cycles();
for ($i = 0; $i < 20; $i++) { (new Skein\Project(backend: 'testc'))->compute((new Graph(['y' => new Add(new Mul($x, T(DType::Float64, [2], [$i, 1])), 1)])), $in); }
echo 'twenty new tensors, twenty plans: ', bgt_stats()['compiles'] - $before, "\n";
--EXPECT--
ordinary: 100 params seen: -1
const params: 1100 params seen: 1
twenty new tensors, twenty plans: 20
