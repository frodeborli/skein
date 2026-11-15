--TEST--
Symbolic dimensions, unknown rank and unknown dtype
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{add, mul, reshape, sum, matmul, slice, permute_dims, broadcast_to, take, where, cast, pad, flip, contiguous};

$x = new Input('x', DType::Float32, [null, 3]);
echo shape($x), $x->ndim, $x->dtype->name, $x->shape->concrete ? ' concrete' : ' symbolic', "\n";
$d = $x->shape[0];
echo get_debug_type($d), ' ', $d->op->name, ' ', $d->dtype->name, ' ', $d->ndim, ' ', json_encode($d->attributes), ' ', $d->operands[0] === $x ? 'of x' : '?', ' ', $x->shape[1], "\n";
echo C($d, ['x' => T(DType::Float32, [5, 3])]), C($x->shape[0], ['x' => T(DType::Float32, [2, 3])]), "\n";
// unknown dimensions propagate
echo shape(add($x, $x)), shape(mul($x, T(DType::Float32, [3]))), shape(add($x, T(DType::Float32, [4, 3]))), shape(sum($x, 1)), shape(sum($x, 0)), shape(permute_dims($x, [1, 0])), shape(matmul($x, T(DType::Float32, [3, 5]))), shape(pad($x, [[1, 1], [0, 0]])), shape(flip($x)), shape(contiguous($x)), "\n";
echo shape(slice($x, [[1, 3]])), shape(slice($x, [[null, null, 2]])), shape(slice($x, [[0, 2], [1, 3]])), shape(take($x, T(DType::Int32, [4]), 1)), shape(where(T(DType::Bool, [3]), $x, 1.0)), shape(cast($x, DType::Int8)), "\n";
echo shape(reshape($x, [-1, 3])), shape(reshape($x, [2, 3])), shape(reshape($x, [-1])), shape(reshape($x, [6, 1])), shape(broadcast_to($x, [4, 5, 3])), "\n";
// the unknown dimension is known when the Input has more information
$y = new Input('y', DType::Float32, [null, null]);
echo shape(add($x, $y)), shape(add($y, $x)), shape(matmul($y, T(DType::Float32, [3, 2]))), "\n";
// broadcasting with unknown dimensions is accepted when built and checked when computed
$e = add($x, $y);
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [4, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [1, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [2, 3])])), "\n";
echo E(fn() => $e->compute(['x' => T(DType::Float32, [4, 3]), 'y' => T(DType::Float32, [4, 1])])->shape->toArray()), "\n";
// a dimension used in a computation
$n = $x->shape[0];
$r = reshape($x, [-1]);
echo C($r, ['x' => T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6])]), "\n";
echo C(Skein\sum($n), ['x' => T(DType::Float32, [2, 3])]), C(add($n, 1), ['x' => T(DType::Float32, [2, 3])]), C(mul($n, $n), ['x' => T(DType::Float32, [7, 3])]), "\n";
// results of operations on symbolic shapes
$z = add($x, 1);
echo $z->shape[0]->op->name, ' ', $z->shape[0]->operands[0] === $z ? 'dim of z' : '?', ' ', C($z->shape[0], ['x' => T(DType::Float32, [4, 3])]), "\n";
// an unknown rank
$u = new Input('u', DType::Float32);
echo $u->dtype->name, ' ', E(fn() => $u->ndim), ' | ', E(fn() => $u->shape), "\n";
echo E(fn() => add($u, 1)->dtype->name), ' ', E(fn() => add($u, $x)->dtype->name), ' ', E(fn() => sum($u)->ndim), ' ', E(fn() => mul($u, $u)->compute(['u' => T(DType::Float32, [2], [3, 4])])), "\n";
echo E(fn() => permute_dims($u, [0])), "\n", E(fn() => slice($u, [[0, 1]])), "\n", E(fn() => pad($u, [[1, 1]])), "\n", E(fn() => $u[0]), "\n", E(fn() => flip($u)), "\n";
echo E(fn() => sum($u, 0)->compute(['u' => T(DType::Float32, [2, 2], [1, 2, 3, 4])])), E(fn() => reshape($u, [-1, 2])->ndim), E(fn() => matmul($u, $u)->compute(['u' => T(DType::Float32, [2], [3, 4])])), "\n";
// an unknown dtype
$w = new Input('w');
echo var_export($w->dtype, true), ' ', E(fn() => add($w, 1)->dtype), ' ', E(fn() => add($w, T(DType::Int8, [1]))->dtype), ' ', E(fn() => Skein\less($w, 1)->dtype->name), "\n";
echo E(fn() => add($w, 1.5)->compute(['w' => T(DType::Int8, [2], [1, 2])])), E(fn() => add($w, 1)->compute(['w' => T(DType::Int8, [2], [1, 2])])), E(fn() => add($w, T(DType::Float32, [2], [1, 2]))->compute(['w' => T(DType::Int16, [2], [1, 2])])), E(fn() => Skein\div($w, 2)->compute(['w' => T(DType::Int16, [2], [1, 2])])), "\n";
echo E(fn() => Skein\neg(Skein\sub($w, 1))->compute(['w' => T(DType::Bool, [1], [true])])), E(fn() => Skein\sqrt($w)->compute(['w' => T(DType::Int8, [1], [4])])), "\n";
--EXPECT--
[?,3]2Float32 symbolic
Skein\Expression Dim Int64 0 {"axis":0} of x 3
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
ValueError: permute_dims() needs a known rank
ValueError: slice() needs a known rank
ValueError: pad() needs a known rank
Error: Cannot index an Expression of unknown rank
ValueError: Skein\flip(): Argument #1 ($x) needs a known rank to flip all axes
Float32[4.0,6.0]2Float3225.0
NULL null null "Bool"
Float64[2.5,3.5]Int8[2,3]Float32[2.0,4.0]Float64[0.5,1.0]
Int64[0]TypeError: sqrt() is not defined for Int8; cast() it to a floating point type first (cast($x, DType::Float32))
