--TEST--
Symbolic dimensions, unknown rank and unknown dtype
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, BroadcastTo, Cast, Contiguous, Div, Flip, Less, MatMul, Mul, Neg, Pad, Permute, Reshape, Slice, Sqrt, Sub, Sum, Take, Where};

$x = new Input('x', DType::Float32, [null, 3]);
echo shape($x), $x->ndim, $x->dtype->name, $x->shape->concrete ? ' concrete' : ' symbolic', "\n";
$d = $x->shape[0];
echo get_debug_type($d), ' ', $d->op->name, ' ', $d->dtype->name, ' ', $d->ndim, ' ', json_encode($d->attributes), ' ', $d->operands[0] === $x ? 'of x' : '?', ' ', $x->shape[1], "\n";
echo C($d, ['x' => T(DType::Float32, [5, 3])]), C($x->shape[0], ['x' => T(DType::Float32, [2, 3])]), "\n";
// unknown dimensions propagate
echo shape(new Add($x, $x)), shape(new Mul($x, T(DType::Float32, [3]))), shape(new Add($x, T(DType::Float32, [4, 3]))), shape(new Sum($x, 1)), shape(new Sum($x, 0)), shape(new Permute($x, [1, 0])), shape(new MatMul($x, T(DType::Float32, [3, 5]))), shape(new Pad($x, [[1, 1], [0, 0]])), shape(new Flip($x)), shape(new Contiguous($x)), "\n";
echo shape(new Slice($x, [[1, 3]])), shape(new Slice($x, [[null, null, 2]])), shape(new Slice($x, [[0, 2], [1, 3]])), shape(new Take($x, T(DType::Int32, [4]), 1)), shape(new Where(T(DType::Bool, [3]), $x, 1.0)), shape(new Cast($x, DType::Int8)), "\n";
echo shape(new Reshape($x, [-1, 3])), shape(new Reshape($x, [2, 3])), shape(new Reshape($x, [-1])), shape(new Reshape($x, [6, 1])), shape(new BroadcastTo($x, [4, 5, 3])), "\n";
// the unknown dimension is known when the Input has more information
$y = new Input('y', DType::Float32, [null, null]);
echo shape(new Add($x, $y)), shape(new Add($y, $x)), shape(new MatMul($y, T(DType::Float32, [3, 2]))), "\n";
// broadcasting with unknown dimensions is accepted when built and checked when computed
$e = new Add($x, $y);
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [4, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [1, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [2, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [4, 1])])->shape->toArray()), "\n";
// a dimension used in a computation
$n = $x->shape[0];
$r = new Reshape($x, [-1]);
echo C($r, ['x' => T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6])]), "\n";
echo C(new Sum($n), ['x' => T(DType::Float32, [2, 3])]), C(new Add($n, 1), ['x' => T(DType::Float32, [2, 3])]), C(new Mul($n, $n), ['x' => T(DType::Float32, [7, 3])]), "\n";
// results of operations on symbolic shapes
$z = new Add($x, 1);
echo $z->shape[0]->op->name, ' ', $z->shape[0]->operands[0] === $z ? 'dim of z' : '?', ' ', C($z->shape[0], ['x' => T(DType::Float32, [4, 3])]), "\n";
// an unknown rank
$u = new Input('u', DType::Float32);
echo $u->dtype->name, ' ', E(fn() => $u->ndim), ' | ', E(fn() => $u->shape), "\n";
echo E(fn() => (new Add($u, 1))->dtype->name), ' ', E(fn() => (new Add($u, $x))->dtype->name), ' ', E(fn() => (new Sum($u))->ndim), ' ', E(fn() => (new Mul($u, $u))->compute(['u' => T(DType::Float32, [2], [3, 4])])), "\n";
echo E(fn() => new Permute($u, [0])), "\n", E(fn() => new Slice($u, [[0, 1]])), "\n", E(fn() => new Pad($u, [[1, 1]])), "\n", E(fn() => $u[0]), "\n", E(fn() => new Flip($u)), "\n";
echo E(fn() => (new Sum($u, 0))->compute(['u' => T(DType::Float32, [2, 2], [1, 2, 3, 4])])), E(fn() => (new Reshape($u, [-1, 2]))->ndim), E(fn() => (new MatMul($u, $u))->compute(['u' => T(DType::Float32, [2], [3, 4])])), "\n";
// an unknown dtype
$w = new Input('w');
echo var_export($w->dtype, true), ' ', E(fn() => (new Add($w, 1))->dtype), ' ', E(fn() => (new Add($w, T(DType::Int8, [1])))->dtype), ' ', E(fn() => (new Less($w, 1))->dtype->name), "\n";
echo E(fn() => (new Add($w, 1.5))->compute(['w' => T(DType::Int8, [2], [1, 2])])), E(fn() => (new Add($w, 1))->compute(['w' => T(DType::Int8, [2], [1, 2])])), E(fn() => (new Add($w, T(DType::Float32, [2], [1, 2])))->compute(['w' => T(DType::Int16, [2], [1, 2])])), E(fn() => (new Div($w, 2))->compute(['w' => T(DType::Int16, [2], [1, 2])])), "\n";
echo E(fn() => (new Neg(new Sub($w, 1)))->compute(['w' => T(DType::Bool, [1], [true])])), E(fn() => (new Sqrt($w))->compute(['w' => T(DType::Int8, [1], [4])])), "\n";
--EXPECT--
[?,3]2Float32 symbolic
Skein\Dim Dim Int64 0 {"axis":0} of x 3
Int645Int642
[?,3][?,3][4,3][?][3][3,?][?,5][?,3][?,3][?,3]
[?,3][?,3][?,2][?,4][?,3][?,3]
[?,3][2,3][?][6,1][4,5,3]
[?,3][?,3][?,2]
Float32[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]]
Float32[[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0],[0.0,0.0,0.0]]
ValueError: Shapes [4, 3] and [2, 3] cannot be broadcast together
[4,3]
Float32[1.0,2.0,3.0,4.0,5.0,6.0]
Int642Int643Int6449
Dim dim of z Int644
Float32 Error: The rank of this Expression is unknown | Error: The rank of this Expression is unknown
"Float32" "Float32" 0 Float32[9.0,16.0]
ValueError: permute() needs a known rank
ValueError: slice() needs a known rank
ValueError: pad() needs a known rank
Error: Cannot index an Expression of unknown rank
ValueError: Skein\Flip::__construct(): Argument #1 ($x) needs a known rank to flip all axes
Float32[4.0,6.0]2Float3225.0
NULL null null "Bool"
Float64[2.5,3.5]Int8[2,3]Float32[2.0,4.0]Float64[0.5,1.0]
Int64[0]TypeError: sqrt() is not defined for Int8; cast() it to a floating point type first (cast($x, DType::Float32))
