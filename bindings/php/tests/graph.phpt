--TEST--
Graph: input discovery and order, duplicate names, compute, aliasing
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Mul, Sub};

$a = new Input('a', DType::Float32, [2]);
$b = new Input('b', DType::Float32, [2]);
$c = new Input('c', DType::Float32, [2]);
$ta = T(DType::Float32, [2], [1, 2]);
$tb = T(DType::Float32, [2], [10, 20]);
$tc = T(DType::Float32, [2], [100, 200]);

// inputs are found by walking the outputs: each node once, first reached, outputs in order, operands left to right
$g = new Graph(['y' => new Add(new Mul($b, $a), $c), 'z' => new Sub($c, $a)]);
echo implode(',', array_keys($g->inputs)), ' ', implode(',', array_keys($g->outputs)), ' ', $g->inputs['a'] === $a ? 'same objects' : 'copies', "\n";
$g2 = new Graph(['z' => new Sub($c, $a), 'y' => new Add(new Mul($b, $a), $c)]);
echo implode(',', array_keys($g2->inputs)), ' ', implode(',', array_keys($g2->outputs)), "\n";
// a shared node and an input reached twice are counted once
$shared = new Mul($a, $a);
echo implode(',', array_keys((new Graph(['p' => new Add($shared, $shared), 'q' => new Add($b, $shared)]))->inputs)), "\n";
// explicit order
$g3 = new Graph(['y' => new Add($a, $b)], [$b, $a]);
echo implode(',', array_keys($g3->inputs)), "\n";
echo E(fn() => new Graph(['y' => new Add($a, $b)], [$a])), "\n", E(fn() => new Graph(['y' => new Add($a, $b)], [$a, $b, $c])), "\n", E(fn() => new Graph(['y' => new Add($a, $b)], [$a, $a])), "\n", E(fn() => new Graph(['y' => new Add($a, $b)], [$a, new Input('b')])), "\n", E(fn() => new Graph(['y' => new Add($a, $b)], [$a, 'b'])), "\n";
// two different Input objects with the same name
$a2 = new Input('a', DType::Float32, [2]);
echo E(fn() => new Graph(['y' => new Add($a, $a2)])), "\n", E(fn() => new Graph(['y' => $a, 'z' => $a2])), "\n", E(fn() => (new Add($a, $a2))->compute(['a' => $ta])), "\n";
// compute: all outputs in declared order, or the named ones in the given order
[$y, $z] = $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc]);
echo S($y), S($z), "\n";
[$z2] = $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc], 'z');
echo S($z2), ' ', json_encode(array_map('S', $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc], 'z', 'y', 'z'))), "\n";
// only the inputs that the requested outputs need must be given; others may be given
echo json_encode(array_map('S', $g->compute(['a' => $ta, 'c' => $tc], 'z'))), json_encode(array_map('S', $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc], 'z'))), "\n";
echo E(fn() => $g->compute(['a' => $ta, 'c' => $tc])), "\n", E(fn() => $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc], 'nope')), "\n", E(fn() => $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc, 'd' => $ta])), "\n", E(fn() => $g->compute(['a' => $ta, 'c' => $tc, 'x' => $ta], 'z')), "\n", E(fn() => $g->compute(['a' => 5, 'b' => $tb, 'c' => $tc])), "\n", E(fn() => $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc], 5)), "\n";
// outputs that are inputs or tensors are returned as they are, computed ones are fresh
$gt = new Graph(['in' => $a, 'const' => $tb, 'sum' => new Add($a, $tb), 'sum2' => new Add($a, $tb)]);
[$o1, $o2, $o3, $o4] = $gt->compute(['a' => $ta]);
echo $o1 === $ta ? 'in is the input' : 'in is a copy', ', ', $o2 === $tb ? 'const is the tensor' : 'const is a copy', ', ', $o3 === $ta || $o3 === $tb ? 'sum aliases' : 'sum is fresh', ', ', $o3 === $o4 ? 'sums are one tensor' : 'sums are two tensors', "\n";
echo $a->compute(['a' => $ta]) === $ta ? 'Input::compute returns the tensor' : 'copy', ' ', $ta === (new Graph(['t' => $ta]))->compute([])[0] ? 'tensor output as is' : 'copy', "\n";
$fresh = (new Add($ta, 0))->compute();
echo $fresh === $ta ? 'alias' : 'fresh', ' ', $fresh->buffer === $ta->buffer ? 'shared buffer' : 'new buffer', ' ', S($fresh), "\n";
// outputs: Expression|Tensor only; numeric keys
echo E(fn() => new Graph(['x' => 5])), "\n", E(fn() => new Graph(['x' => 'a'])), "\n";
$gn = new Graph([new Add($a, 1), new Mul($a, 2)]);
echo json_encode(array_keys($gn->outputs)), ' ', json_encode(array_map('S', $gn->compute(['a' => $ta]))), json_encode(array_map('S', $gn->compute(['a' => $ta], '1'))), E(fn() => $gn->compute(['a' => $ta], 'x')), "\n";
$ge = new Graph([]);
echo json_encode($ge->compute([])), json_encode($ge->inputs), json_encode($ge->outputs), "\n";
// properties
echo E(function () use ($g) { $g->inputs = []; }), "\n", E(fn() => clone $g), "\n", E(fn() => serialize($g)), "\n";
$arr = $g->inputs;
$arr['zz'] = 1;
echo count($g->inputs), ' ', json_encode(array_keys($g->outputs)), "\n";
// plans are cached per requested output set: the same results again
$again = $g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc]);
echo S($again[0]), S($again[1]), "\n";
// results are independent tensors: changing one does not change the next compute
$again[0][0] = 5.0;
echo S($g->compute(['a' => $ta, 'b' => $tb, 'c' => $tc])[0]), "\n";
--EXPECT--
b,a,c y,z same objects
c,a,b z,y
a,b
b,a
ValueError: The inputs list is missing input 'b'
ValueError: Input 'c' is not used by the outputs
ValueError: Input 'a' is listed twice
ValueError: Input 'b' is not used by the outputs
TypeError: The inputs must be a list of Skein\Input objects, string given
ValueError: Two different inputs are named 'a': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it
ValueError: Two different inputs are named 'a': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it
ValueError: Two different inputs are named 'a': name them apart (new Input('left', ...), a layer's input: new Linear(8, 4, input: 'left')), or pass one Input to both to share it
Float32[110.0,240.0]Float32[99.0,198.0]
Float32[99.0,198.0] ["Float32[99.0,198.0]","Float32[110.0,240.0]","Float32[99.0,198.0]"]
["Float32[99.0,198.0]"]["Float32[99.0,198.0]"]
ValueError: Missing input 'b'
ValueError: Unknown output 'nope'
ValueError: Unknown input 'd'
ValueError: Unknown input 'x'
ValueError: Input 'a' must have shape [2], got []
TypeError: An output name must be of type string, int given
in is the input, const is the tensor, sum is fresh, sums are two tensors
Input::compute returns the tensor tensor output as is
fresh new buffer Float32[1.0,2.0]
TypeError: Output 'x' must be a Buffers\TensorAggregate (an Expression, a Tensor), int given
TypeError: Output 'x' must be a Buffers\TensorAggregate (an Expression, a Tensor), string given
[0,1] ["Float32[2.0,3.0]","Float32[2.0,4.0]"]["Float32[2.0,4.0]"]ValueError: Unknown output 'x'
[][][]
Error: Property Skein\Graph::$inputs is read-only
Error: Trying to clone an uncloneable object of class Skein\Graph
Exception: Serialization of 'Skein\Graph' is not allowed
3 ["y","z"]
Float32[110.0,240.0]Float32[99.0,198.0]
Float32[110.0,240.0]
