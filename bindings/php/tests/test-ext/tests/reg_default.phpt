--TEST--
Backend registry: selection by priority and withBackend, INI setting
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{add, mul};

// without the INI setting the test backend has the priority -1 and the reference backend 0
echo json_encode(Skein\backends()), "\n";
$x = new Input('x', DType::Float64, [2]);
$tx = T(DType::Float64, [2], [3, 4]);
$e = add(mul($x, 2), 1);
echo S($e->compute(['x' => $tx])), ' ', bgt_stats()['runs'], "\n";
echo S((new Graph(['y' => $e]))->withBackend('test')->compute(['x' => $tx])[0]), ' ', bgt_stats()['runs'], "\n";
ini_set('skein.backend', 'test');
echo S($e->compute(['x' => $tx])), ' ', bgt_stats()['runs'], "\n";
// the registry: the backend structure is copied; names are unique
echo E(fn() => (new Graph(['y' => $e]))->withBackend('Reference')), "\n";
--EXPECT--
{"reference":["cpu"],"test":["cpu","test:0"],"testc":["cpu","test:0"]}
Float64[7.0,9.0] 0
Float64[3.0,1.0,0.0] 1
Float64[3.0,1.0,0.0] 2
ValueError: Unknown backend 'Reference'
