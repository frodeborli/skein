--TEST--
Input: names of symbolic dimensions are kept
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\Add;

$x = new Input('x', DType::Float32, ['batch', 4, null, 'seq']);
echo shape($x), ' ', json_encode($x->attributes), ' ', $x->ndim, "\n";
echo json_encode((new Input('y', DType::Float32, [2, 3]))->attributes), json_encode((new Input('z', null, [null]))->attributes), json_encode((new Input('w'))->attributes), "\n";
// a name is a symbolic dimension: any size is accepted, the same name does not force the same size (it is for the reader)
$g = new Graph(['s' => new Add(new Input('a', DType::Float32, ['n']), new Input('b', DType::Float32, ['n']))]);
echo json_encode($g->compute(['a' => T(DType::Float32, [2], [1, 2]), 'b' => T(DType::Float32, [2], [3, 4])])[0]->jsonSerialize()), "\n";
echo E(fn() => $g->compute(['a' => T(DType::Float32, [2, 2]), 'b' => T(DType::Float32, [2])])), "\n";
echo E(fn() => new Input('v', null, [''])), "\n", E(fn() => new Input('v', null, [-1])), "\n";
echo json_encode($x->shape[0] instanceof Skein\Expression), json_encode($x->shape[1]), "\n";
--EXPECT--
[?,4,?,?] {"dims":["batch",4,null,"seq"]} 4
[][][]
[4,6]
ValueError: Input 'a' must have shape [?], got [2, 2]
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
true4
