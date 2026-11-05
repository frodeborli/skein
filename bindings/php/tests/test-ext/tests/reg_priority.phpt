--TEST--
Backend registry: selection by priority, withBackend, INI, device of the inputs, supports(), options, bound inputs
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--INI--
skein_test.priority=10
--FILE--
<?php
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{add, mul, sub};

// the test backend has the priority 10 (INI), the reference backend 0
echo json_encode(Skein\backends()), "\n";
$x = new Input('x', DType::Float64, [2]);
$tx = T(DType::Float64, [2], [3, 4]);
$e = add(mul($x, 2), 1);
// by priority: the test backend answers
$r = $e->compute(['x' => $tx]);
echo S($r), ' ', json_encode(bgt_stats()), "\n";
// the stats say what arrived: one input, no parameters; 3 steps (input, constant, mul, constant, add = 5)
$r = (new Graph(['y' => add(mul($x, $tx), $tx)]))->compute(['x' => T(DType::Float64, [2], [100, 200])])[0];
echo S($r), ' ', json_encode(bgt_stats()), "\n";
// Graph::withBackend wins over the priority
$g = new Graph(['y' => add($x, 1)]);
echo json_encode(array_map('S', $g->withBackend('reference')->compute(['x' => $tx]))), ' ', json_encode(array_map('S', $g->compute(['x' => $tx]))), ' ', json_encode(array_map('S', $g->withBackend('test')->compute(['x' => $tx]))), "\n";
// withBackend and the original are independent
$gr = $g->withBackend('reference');
echo json_encode(array_map('S', $g->compute(['x' => $tx]))), json_encode(array_map('S', $gr->compute(['x' => $tx]))), json_encode(array_map('S', $gr->withInputs(['x' => 5])->compute([]))), "\n";
// the INI setting beats the priority, withBackend beats the INI
ini_set('skein.backend', 'reference');
echo json_encode(array_map('S', $g->compute(['x' => $tx]))), json_encode(array_map('S', $g->withBackend('test')->compute(['x' => $tx]))), "\n";
ini_set('skein.backend', 'nope');
echo E(fn() => $g->compute(['x' => $tx])), "\n";
ini_set('skein.backend', '');
echo json_encode(array_map('S', $g->compute(['x' => $tx]))), "\n";
// the device of the inputs decides: a tensor on "test:0" can only be computed by the test backend, even against the INI
$d = bgt_device_tensor(2);
ini_set('skein.backend', 'reference');
echo S(add($d, 1)->compute()), ' ', E(fn() => add($d, 1)->withInputs([])->compute()) === S(add($d, 1)->compute()) ? 'same' : 'differs', "\n";
ini_set('skein.backend', '');
echo E(fn() => (new Graph(['y' => add($d, 1)]))->withBackend('reference')->compute([])), "\n";
echo E(fn() => (new Graph(['y' => add($x, $d)]))->compute(['x' => $tx])[0]), "\n";
$d2 = bgt_device_tensor(2);
echo E(fn() => add($d, $d2)->compute()), "\n";
// supports(): a backend that cannot run the graph is skipped; an explicit choice throws
bgt_set_supports(false);
$h = mul($x, 3);
echo S($h->compute(['x' => $tx])), ' ', E(fn() => (new Graph(['y' => mul($x, 4)]))->withBackend('test')->compute(['x' => $tx])), ' ', E(fn() => add($d, 7)->compute()), "\n";
bgt_set_supports(true);
// options reach compile(); a compile error is thrown
$gl = $g->withBackend('test', ['label' => 'hello']);
$gl->compute(['x' => $tx]);
echo bgt_stats()['label'], ' ', E(fn() => $g->withBackend('test', ['fail' => 1])->compute(['x' => $tx])), "\n";
echo E(fn() => $g->withBackend('test', ['fail' => 1])->compute(['x' => $tx])), "\n";
--EXPECT--
{"test":["cpu","test:0"],"testc":["cpu","test:0"],"reference":["cpu"]}
Float64[3.0,1.0,0.0] {"compiles":1,"runs":1,"frees":0,"ninputs":1,"nparams":0,"nsteps":5,"params_seen":-1}
Float64[103.0,1.0,1.0] {"compiles":2,"runs":2,"frees":0,"ninputs":1,"nparams":1,"nsteps":4,"params_seen":-1}
["Float64[4.0,5.0]"] ["Float64[3.0,1.0,0.0]"] ["Float64[3.0,1.0,0.0]"]
["Float64[3.0,1.0,0.0]"]["Float64[4.0,5.0]"]["Float646.0"]
["Float64[4.0,5.0]"]["Float64[3.0,1.0,0.0]"]
ValueError: The INI setting skein.backend names an unknown backend 'nope'
["Float64[3.0,1.0,0.0]"]
Float64[1.0,0.0,1.0] same
Error: The reference backend computes on host memory only; use Tensor::to(CpuDevice::get())
Float64[4.0,1.0,1.0]
Float64[2.0,0.0,2.0]
Float64[9.0,12.0] ValueError: Backend 'test' cannot run this graph Error: No backend can compute this graph on the device 'test:0'
hello RuntimeException: the test backend was asked to fail
RuntimeException: the test backend was asked to fail
