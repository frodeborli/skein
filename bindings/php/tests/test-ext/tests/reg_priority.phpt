--TEST--
Backend registry: selection by priority, a Project's backend, device of the inputs, supports(), options, bound inputs
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--INI--
skein_test.priority=10
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op, Add, Mul};

// the test backend has the priority 10 (INI), the reference backend 0
echo json_encode(Skein\backends()), "\n";
$x = new Input('x', DType::Float64, [2]);
$tx = T(DType::Float64, [2], [3, 4]);
$e = new Add(new Mul($x, 2), 1);
// by priority: the test backend answers
$r = $e->compute(['x' => $tx]);
echo S($r), ' ', json_encode(bgt_stats()), "\n";
// the stats say what arrived: one input, no parameters; 3 steps (input, constant, mul, constant, add = 5)
$r = (new Graph(['y' => new Add(new Mul($x, $tx), $tx)]))->compute(['x' => T(DType::Float64, [2], [100, 200])])[0];
echo S($r), ' ', json_encode(bgt_stats()), "\n";
// a Project's backend wins over the priority
$g = new Graph(['y' => new Add($x, 1)]);
echo json_encode(array_map('S', (new Skein\Project(backend: 'reference'))->compute($g, ['x' => $tx]))), ' ', json_encode(array_map('S', $g->compute(['x' => $tx]))), ' ', json_encode(array_map('S', (new Skein\Project(backend: 'test'))->compute($g, ['x' => $tx]))), "\n";
// the default project and a Project with a backend are independent
$pr = new Skein\Project(backend: 'reference');
echo json_encode(array_map('S', $g->compute(['x' => $tx]))), json_encode(array_map('S', $pr->compute($g, ['x' => $tx]))), json_encode(array_map('S', $pr->compute($g->withInputs(['x' => 5]), []))), "\n";
// an unknown backend is refused
echo E(fn() => new Skein\Project(backend: 'nope')), "\n";
// the device of the inputs decides: a tensor on "test:0" can only be computed by the test backend
$d = bgt_device_tensor(2);
echo S((new Add($d, 1))->compute()), ' ', E(fn() => (new Add($d, 1))->withInputs([])->compute()) === S((new Add($d, 1))->compute()) ? 'same' : 'differs', "\n";
// (round 97) the reference backend reads a device tensor through a copy in host memory; the test backend cannot make one (no transfer)
echo E(fn() => (new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => new Add($d, 1)])), [])), "\n";
echo E(fn() => (new Graph(['y' => new Add($x, $d)]))->compute(['x' => $tx])[0]), "\n";
$d2 = bgt_device_tensor(2);
echo E(fn() => (new Add($d, $d2))->compute()), "\n";
// supports(): a backend that cannot run the graph is skipped; an explicit choice throws
bgt_set_supports(false);
$h = new Mul($x, 3);
echo S($h->compute(['x' => $tx])), ' ', E(fn() => (new Skein\Project(backend: 'test'))->compute((new Graph(['y' => new Mul($x, 4)])), ['x' => $tx])), ' ', E(fn() => (new Add($d, 7))->compute()), "\n";
bgt_set_supports(true);
// options reach compile(); a compile error is thrown
(new Skein\Project(backend: 'test', options: ['label' => 'hello']))->compute($g, ['x' => $tx]);
echo bgt_stats()['label'], ' ', E(fn() => (new Skein\Project(backend: 'test', options: ['fail' => 1]))->compute($g, ['x' => $tx])), "\n";
echo E(fn() => (new Skein\Project(backend: 'test', options: ['fail' => 1]))->compute($g, ['x' => $tx])), "\n";
--EXPECTF--
{"test":["cpu","test:0"],"testc":["cpu","test:0"],"test_static":["cpu","test:0"],"reference":["cpu"]}
Float64[3.0,1.0,0.0] {"compiles":1,"runs":1,"frees":0,"ninputs":1,"nparams":0,"nsteps":5,"params_seen":-1}
Float64[103.0,1.0,1.0] {"compiles":2,"runs":2,"frees":0,"ninputs":1,"nparams":1,"nsteps":4,"params_seen":-1}
["Float64[4.0,5.0]"] ["Float64[3.0,1.0,0.0]"] ["Float64[3.0,1.0,0.0]"]
["Float64[3.0,1.0,0.0]"]["Float64[4.0,5.0]"]["Float646.0"]
ValueError: new Project(): no backend 'nope' (%s)
Float64[1.0,0.0,1.0] same
Error: No backend can move this tensor (on test:0) to the host
Float64[4.0,1.0,1.0]
Float64[2.0,0.0,2.0]
Float64[9.0,12.0] ValueError: Backend 'test' cannot run this graph Error: No backend can compute this graph on the device 'test:0'
hello RuntimeException: the test backend was asked to fail
RuntimeException: the test backend was asked to fail
