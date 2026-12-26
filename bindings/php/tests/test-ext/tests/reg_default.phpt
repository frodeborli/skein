--TEST--
Backend registry: selection by priority and a Project's backend
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Mul};

// without the INI setting the test backend has the priority -1 and the reference backend 0
echo json_encode(Skein\backends()), "\n";
$x = new Input('x', DType::Float64, [2]);
$tx = T(DType::Float64, [2], [3, 4]);
$e = new Add(new Mul($x, 2), 1);
echo S($e->compute(['x' => $tx])), ' ', bgt_stats()['runs'], "\n";
echo S((new Skein\Project(backend: 'test'))->compute((new Graph(['y' => $e])), ['x' => $tx])[0]), ' ', bgt_stats()['runs'], "\n";
// the registry: the backend structure is copied; names are unique
echo E(fn() => new Skein\Project(backend: 'Reference')), "\n";
--EXPECTF--
{"reference":["cpu"],"test":["cpu","test:0"],"testc":["cpu","test:0"],"test_static":["cpu","test:0"]}
Float64[7.0,9.0] 0
Float64[3.0,1.0,0.0] 1
ValueError: new Project(): no backend 'Reference' (%s)
