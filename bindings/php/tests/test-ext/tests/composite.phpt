--TEST--
Composite external nodes: the backend that names the node runs it, any other runs its decomposition
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{add, mul};

$x = new Input('x', DType::Float64, [2]);
$w = new Input('w', DType::Float64, [2]);
[$a, $b] = bgt_composite([$x, $w]);
echo json_encode($a->inputs[0]->attributes), "\n";
$g = new Graph(['y' => add($a, 1), 'z' => mul($b, 10)]);
$in = ['x' => T(DType::Float64, [2], [1, 2]), 'w' => T(DType::Float64, [2], [3, 4])];

// the reference backend does not name the node: it runs the decomposition (out0 = x * 2 + w, out1 = w)
$r0 = bgt_stats()['runs'];
[$y, $z] = $g->withBackend('reference')->compute($in);
echo S($y), S($z), ' test backend runs: ', bgt_stats()['runs'] - $r0, "\n";
// the backend that names it runs the node itself, in one run
[$y, $z] = $g->withBackend('test')->compute($in);
echo 'test backend runs: ', bgt_stats()['runs'] - $r0, ' nsteps ', bgt_stats()['nsteps'], "\n";
// no backend chosen: the node is run natively where a backend can (the reference backend cannot), the decomposition otherwise
bgt_set_supports(false);
[$y, $z] = $g->compute($in);
echo S($y), S($z), ' runs: ', bgt_stats()['runs'] - $r0, "\n";
bgt_set_supports(true);
// a single Expression
bgt_set_supports(false);
echo S($a->compute($in)), "\n";
bgt_set_supports(true);
// withInputs, then the decomposition
$g2 = $g->withInputs(['w' => T(DType::Float64, [2], [100, 200])]);
[$y, $z] = $g2->withBackend('reference')->compute(['x' => $in['x']]);
echo S($y), S($z), "\n";
// repeated: the expanded graph is cached
[$y] = $g->withBackend('reference')->compute($in);
echo S($y), "\n";
echo E(fn() => bgt_composite([1])), "\n";
--EXPECT--
{"name":"bgt-composite","backends":["test"],"attributes":{"scale":2},"composite":true}
Float64[6.0,9.0]Float64[30.0,40.0] test backend runs: 0
test backend runs: 1 nsteps 9
Float64[6.0,9.0]Float64[30.0,40.0] runs: 1
Float64[5.0,8.0]
Float64[103.0,205.0]Float64[1000.0,2000.0]
Float64[6.0,9.0]
ValueError: two operands
