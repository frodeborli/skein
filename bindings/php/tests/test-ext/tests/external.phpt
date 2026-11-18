--TEST--
External nodes: opaque nodes with several outputs that compose with primitives, run by the backend that claims them
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph, Op};
use Skein\{Add, Mul};
$x = new Input('x', DType::Float64, [2]);
$w = new Input('w', DType::Float64, [2]);
[$a, $b] = bgt_external([$x, $w], 2);
// (round 61: the node is its first result, as every operation of several results; ->results lists them all)
echo $a->op->name, ' ', $a->dtype->name, shape($a), ' ', json_encode($a->attributes), ' ', $b->op->name, ' ', json_encode(array_keys($a->results)), ' ', json_encode(array_keys($b->results)), ' ', count($a->operands), "\n";
// they are ordinary Expressions: the primitives compose with them, inputs are found by walking
$g = new Graph(['y' => new Add($a, 1), 'z' => new Mul($b, $b)]);
echo implode(',', array_keys($g->inputs)), "\n";
// the reference backend cannot run it
echo E(fn() => $a->compute(['x' => T(DType::Float64, [2], [1, 2]), 'w' => T(DType::Float64, [2], [3, 4])])), "\n";
echo E(fn() => (new Skein\Project(backend: 'reference'))->compute($g, ['x' => T(DType::Float64, [2], [1, 2]), 'w' => T(DType::Float64, [2], [3, 4])])), "\n";
// the backend that claims the node runs it, all outputs of the node in one run
$in = ['x' => T(DType::Float64, [2], [1, 2]), 'w' => T(DType::Float64, [2], [3, 4])];
[$y, $z] = (new Skein\Project(backend: 'test'))->compute($g, $in);
echo count(bgt_stats()) > 0 ? 'ran' : '', ' steps=', bgt_stats()['nsteps'], ' ninputs=', bgt_stats()['ninputs'], "\n";
// withInputs binds the model's inputs: weights become tensors
$g2 = $g->withInputs(['w' => T(DType::Float64, [2], [100, 200])]);
echo implode(',', array_keys($g2->inputs)), ' ', json_encode(array_map(fn($t) => $t->dtype->name, (new Skein\Project(backend: 'test'))->compute($g2, ['x' => $in['x']]))), ' nparams=', bgt_stats()['nparams'], "\n";
$e2 = $a->withInputs(['x' => 5.0]);
echo $e2->op->name, ' ', $e2->operands[0]->op->name, ' ', $a->operands[0] === $x ? 'original intact' : 'changed', "\n";
// the plan is keyed by the node's key: another payload with the same key shares it
$c0 = bgt_stats()['compiles'];
[$a2] = bgt_external([$x, $w]);
(new Skein\Project(backend: 'test'))->compute((new Graph(['y' => new Add($a2, 1)])), $in);
(new Skein\Project(backend: 'test'))->compute((new Graph(['y' => new Add(bgt_external([$x, $w])[0], 1)])), $in);
echo 'compiles +', bgt_stats()['compiles'] - $c0, "\n";
echo E(fn() => bgt_external([1])), "\n";
unset($a, $b, $a2, $e2, $g, $g2, $y, $z);
gc_collect_cycles();
echo 'payloads freed: ', bgt_payloads_freed() >= 1 ? 'yes' : bgt_payloads_freed(), "\n";
--EXPECT--
External Float64[3] {"name":"bgt-model","decomposable":false} External [0,1] [0,1] 2
x,w
Float64[4.0,2.0,0.0]
ValueError: Backend 'reference' cannot run this graph: it contains 'bgt-model', an external node that only a backend that claims it can run
ran steps=8 ninputs=2
x ["Float64","Float64"] nparams=1
External Constant original intact
compiles +1
TypeError: An operand of 'bgt-model' must be a Tensor or an Expression
payloads freed: yes
