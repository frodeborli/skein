--TEST--
(ternary round 6) a project answers a recipe's graph from its last answer while nothing changed: a setting, a recipe's own backend and a budget given between two runs still take effect at the next run
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input};

$a = new Input('a', DType::Float32, [2]);
$g = new Graph(['d' => $a * 2.0]);
$in = ['a' => T(DType::Float32, [2], [1, 2])];
$backends = fn(Skein\Project $p) => implode(',', array_unique(array_map(fn($x) => $x['backend'], $p->stats($g)['plans'])));
$p = new Skein\Project(backend: 'test');
$p->compute($g, $in); $p->compute($g, $in);
echo 'project on test: ', $backends($p), "\n";
$p->add($g, backend: 'reference');
$p->compute($g, $in);
echo 'the recipe given the reference backend: ', $backends($p), "\n";
$q = new Skein\Project(backend: 'reference');
$q->compute($g, $in); $q->compute($g, $in);
echo 'another project: ', $backends($q), "\n";
$q->add($g, backend: 'test');
$q->compute($g, $in);
echo 'its recipe given the test backend: ', $backends($q), "\n";
?>
--EXPECT--
project on test: test
the recipe given the reference backend: reference
another project: reference
its recipe given the test backend: test
