--TEST--
withInputs and a Project's backend: immutability and substitution
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
function nm($i) { return $i instanceof Tensor ? 'tensor' : ($i->name ?? $i->op->name); }

use Skein\{Add, Cast, Mul, Sub};
$x = new Input('x', DType::Float32, [2]);
$w = new Input('w', DType::Float32, [2]);
$tx = T(DType::Float32, [2], [1, 2]);
$tw = T(DType::Float32, [2], [10, 20]);
$e = new Add(new Mul($x, $w), 1);
// substitute by a tensor, an expression, a scalar
$e1 = $e->withInputs(['w' => $tw]);
echo C($e1, ['x' => $tx]), ' ', json_encode(array_map('nm', $e1->operands[0]->operands)), ' ', get_debug_type($e1->operands[0]->operands[1]), ' ', S($e1->operands[0]->operands[1]->getTensor()) === S($tw) ? 'its numbers' : '?', "\n";
$e2 = $e->withInputs(['x' => new Sub($w, 1)]);
echo C($e2, ['w' => $tw]), "\n";
$e3 = $e->withInputs(['x' => 3]);
echo C($e3, ['w' => $tw]), ' ', $e3->dtype->name, "\n";
$e4 = $e->withInputs(['x' => 2.5, 'w' => $tx]);
echo C($e4), ' ', $e4->dtype->name, "\n";
// the original is unchanged; sharing is kept where nothing changed
echo C($e, ['x' => $tx, 'w' => $tw]), ' ', $e->operands[0]->operands[0] === $x ? 'original intact' : 'changed', "\n";
$unchanged = new Add($x, 1);
echo $unchanged->withInputs(['x' => $x]) === $unchanged ? 'same object when nothing changed' : 'rebuilt', "\n";
$sh = new Mul($x, $x);
$r = (new Add($sh, $sh))->withInputs(['x' => $tw]);
echo $r->operands[0] === $r->operands[1] ? 'shared node stays shared' : 'duplicated', ' ', C($r), "\n";
// the substitute is checked by the same rules: errors surface on the line
echo E(fn() => $e->withInputs(['w' => T(DType::Float32, [3])])), "\n", E(fn() => $e->withInputs(['nope' => 1])), "\n", E(fn() => 'renamed: ' . implode(',', array_keys((new Skein\Graph(['y' => $e->withInputs(['x' => 'a'])]))->inputs))), "\n", E(fn() => $e->withInputs(['x' => T(DType::Float16, [2]), 'w' => T(DType::BFloat16, [2])])), "\n";
// a bare input
echo get_debug_type($x->withInputs(['x' => $tx])), ' ', $x->withInputs(['x' => $tx])->op->name, ' ', C($x->withInputs(['x' => $tx])), ' ', C($x->withInputs(['x' => 4])), ' ', E(fn() => $x->withInputs(['w' => 1])), "\n";
// a new input takes the place of an old one
$z = new Input('z', DType::Float32, [2]);
echo C($e->withInputs(['x' => $z, 'w' => $z]), ['z' => $tx]), "\n";
// unknown dtypes become known by the substitute
$u = new Input('u');
$eu = new Add($u, 1);
echo var_export($eu->dtype, true), ' ', $eu->withInputs(['u' => $tx])->dtype->name, ' ', $eu->withInputs(['u' => T(DType::Int8, [1])])->dtype->name, ' ', $eu->withInputs(['u' => 1.5])->dtype->name, "\n";
// Graph::withInputs
$g = new Graph(['y' => new Add(new Mul($x, $w), 1), 'z' => new Sub($w, $x)]);
$g2 = $g->withInputs(['w' => $tw]);
echo implode(',', array_keys($g->inputs)), ' ', implode(',', array_keys($g2->inputs)), ' ', json_encode(array_map('S', $g2->compute(['x' => $tx]))), ' ', json_encode(array_map('S', $g->compute(['x' => $tx, 'w' => $tw]))), "\n";
$g3 = $g->withInputs(['x' => $tx, 'w' => $tw]);
echo json_encode(array_keys($g3->inputs)), json_encode(array_map('S', $g3->compute([]))), ' ', json_encode(array_map('S', $g->withInputs(['w' => $x])->compute(['x' => $tx]))), "\n";
echo E(fn() => $g->withInputs(['q' => 1])), "\n", E(fn() => $g->withInputs(['x' => []])), "\n", E(fn() => $g->withInputs([])->compute(['x' => $tx, 'w' => $tw])), "\n";
// an output that is an input
$gi = new Graph(['out' => $x]);
$gi2 = $gi->withInputs(['x' => $tw]);
echo get_debug_type($gi2->outputs['out']), ' ', S($gi2->compute([])[0]) === S($tw) ? 'its numbers' : '?', ' ', json_encode($gi2->inputs), "\n";
// a Project with a backend
$pb = new Skein\Project(backend: 'reference');
echo get_debug_type($g), ' ', implode(',', array_keys($g->inputs)), ' ', json_encode(array_map('S', $pb->compute($g, ['x' => $tx, 'w' => $tw]))), ' ', json_encode(array_keys($g->withInputs(['w' => 2])->inputs)), ' ', json_encode(array_map('S', $pb->compute($g->withInputs(['w' => 2]), ['x' => $tx]))), "\n";
echo E(fn() => new Skein\Project(backend: 'nope')), "\n", E(fn() => (new Skein\Project(backend: 'reference', options: ['matmul_precision' => 'highest']))->compute($g, ['x' => $tx, 'w' => $tw])[0]), "\n";
echo json_encode(Skein\backends()['reference']), "\n";
--EXPECTF--
Float32[11.0,41.0] ["x","Tensor"] Skein\Tensor its numbers
Float32[91.0,381.0]
Float32[31.0,61.0] Float32
Float32[3.5,6.0] Float32
Float32[11.0,41.0] original intact
same object when nothing changed
shared node stays shared Float32[200.0,800.0]
ValueError: Shapes [2] and [3] cannot be broadcast together
ValueError: Unknown input 'nope'
"renamed: a,w"
TypeError: Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
Skein\Contiguous Contiguous Float32[1.0,2.0] Int644 ValueError: Unknown input 'w'
Float32[2.0,5.0]
NULL Float32 Int8 Float64
x,w x ["Float32[11.0,41.0]","Float32[9.0,18.0]"] ["Float32[11.0,41.0]","Float32[9.0,18.0]"]
[]["Float32[11.0,41.0]","Float32[9.0,18.0]"] ["Float32[2.0,5.0]","Float32[0.0,0.0]"]
ValueError: Unknown input 'q'
TypeError: a PHP array is not a tensor; use Tensor::fromArray()
[[11,41],[9,18]]
Skein\Tensor its numbers []
Skein\Graph x,w ["Float32[11.0,41.0]","Float32[9.0,18.0]"] ["x"] ["Float32[3.0,5.0]","Float32[1.0,0.0]"]
ValueError: new Project(): no backend 'nope' (%s)
Float32[11.0,41.0]
["cpu"]
