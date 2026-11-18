--TEST--
Dynamic shapes: reshape, broadcast_to, full and arange with 0-d integer Expressions; shape_of
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Add, Arange, BroadcastTo, Full, Mul, Reshape, ShapeOf, Take};

$x = new Input('x', DType::Float32, [null, 3]);
$tx = T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6]);
$n = $x->shape[0];
// dynamic dimensions are 0-d integer Expressions: they are read when computing; inference keeps the result symbolic
$r = new Reshape($x, [$n, 1, 3]);
echo shape($r), ' ', C($r, ['x' => $tx]), ' ', json_encode(array_map(fn($v) => is_object($v) ? '<'.$v->op->name.'>' : $v, $r->attributes['shape'])), "\n";
echo shape(new Reshape($x, [$n, -1])), shape(new Reshape($x, [-1, $x->shape[1]])), C(new Reshape($x, [-1, $n]), ['x' => T(DType::Float32, [3, 3], range(1, 9))]), C(new Reshape($x, [new Add($n, 1), -1]), ['x' => $tx]), "\n";
echo shape(new BroadcastTo(T(DType::Int8, [1, 3]), [$n, 3])), C(new BroadcastTo(T(DType::Int8, [1, 3], [1, 2, 3]), [$n, 3]), ['x' => $tx]), C(new BroadcastTo(T(DType::Int8, [], [7]), [new Mul($n, 2)]), ['x' => $tx]), "\n";
echo shape(new Full([$n, 2], 5)), C(new Full([$n, 2], 5), ['x' => $tx]), C(new Full([$n], 1.5, DType::Float16), ['x' => $tx]), C(new Full([0, $n], 1), ['x' => $tx]), "\n";
echo shape(new Arange($n)), C(new Arange($n), ['x' => T(DType::Float32, [4, 3])]), C(new Arange(1, $n), ['x' => T(DType::Float32, [4, 3])]), C(new Arange($n, 0, -1), ['x' => T(DType::Float32, [3, 3])]), C(new Arange(0, new Add($n, 5), new Add($n, 1)), ['x' => T(DType::Float32, [2, 3])]), C(new Arange($n, null, 1, DType::Float32), ['x' => $tx]), "\n";
// dynamic bounds in position arguments, and the position of an Expression as an arange of a slice
$e = new Take($x, new Arange($n), 0);
echo shape($e), C($e, ['x' => $tx]), "\n";
// shape_of
$s = new ShapeOf($x);
echo $s->dtype->name, shape($s), ' ', $s->op->name, ' ', C($s, ['x' => $tx]), C(new ShapeOf($tx)), C(new ShapeOf(T(DType::Int8, [], [1]))), C(new ShapeOf(T(DType::Int8, [0, 4]))), ' ', C(new Reshape($x, (new ShapeOf($x))->shape[0] > 0 ? [-1] : [-1]), ['x' => $tx]), "\n";
echo C(new Arange((new ShapeOf($x))[0]), ['x' => $tx]), C(new Mul(new ShapeOf($x), 2), ['x' => $tx]), "\n";
echo E(fn() => new ShapeOf(new Input('u'))), "\n";
// errors: when built, and when computed
echo E(fn() => new Reshape($x, [T(DType::Float32, []), 3])), "\n", E(fn() => new Reshape($x, [T(DType::Int32, [2]), 3])), "\n", E(fn() => new Full([$x], 1)), "\n";
echo E(fn() => (new Reshape($x, [$n, 4]))->compute(['x' => $tx])), "\n", E(fn() => (new Reshape($x, [T(DType::Int32, [], [-2]), 3]))->compute(['x' => $tx])), "\n", E(fn() => (new BroadcastTo($x, [$n, 4]))->compute(['x' => $tx])), "\n", E(fn() => (new Arange($n, 5, 0))->compute(['x' => $tx])), "\n", E(fn() => (new Arange($n, 5, T(DType::Int32, [], [0])))->compute(['x' => $tx])), "\n", E(fn() => new Arange($x)), "\n";
// the plan does not depend on the values
$g = new Reshape($x, [$n, -1]);
echo C($g, ['x' => T(DType::Float32, [1, 3], [1, 2, 3])]), C($g, ['x' => T(DType::Float32, [3, 3], range(1, 9))]), "\n";
--EXPECT--
[?,1,3] Float32[[[1.0,2.0,3.0]],[[4.0,5.0,6.0]]] ["<Dim>",1,3]
[?,?][?,3]Float32[[1.0,2.0,3.0],[4.0,5.0,6.0],[7.0,8.0,9.0]]Float32[[1.0,2.0],[3.0,4.0],[5.0,6.0]]
[?,3]Int8[[1,2,3],[1,2,3]]Int8[7,7,7,7]
[?,2]Int64[[5,5],[5,5]]Float16[1.5,1.5]Int64[]
[?]Int64[0,1,2,3]Int64[1,2,3]Int64[3,2,1]Int64[0,3,6]Float32[0.0,1.0]
[?,3]Float32[[1.0,2.0,3.0],[4.0,5.0,6.0]]
Int64[2] ShapeOf Int64[2,3]Int64[2,3]Int64[]Int64[0,4] Float32[1.0,2.0,3.0,4.0,5.0,6.0]
Int64[0,1]Int64[4,6]
ValueError: shape_of() needs a known rank
TypeError: Skein\Reshape::__construct(): Argument #2 ($shape) a dynamic dimension must be an integer tensor, Float32 given
ValueError: Skein\Reshape::__construct(): Argument #2 ($shape) a dynamic dimension must be a 0-d tensor
ValueError: Skein\Full::__construct(): Argument #1 ($shape) a dynamic dimension must be a 0-d tensor
ValueError: Cannot reshape a tensor of shape [2, 3] into [2, 4]
ValueError: A dynamic dimension is -2: dimensions cannot be negative
ValueError: Cannot broadcast a tensor of shape [?, 3] to [?, 4]
ValueError: Skein\Arange::__construct(): Argument #3 ($step) must not be zero
ValueError: arange(): the step must not be zero
TypeError: Skein\Arange::__construct(): Argument #1 ($start) a dynamic bound must be a 0-d integer tensor
Float32[[1.0,2.0,3.0]]Float32[[1.0,2.0,3.0],[4.0,5.0,6.0],[7.0,8.0,9.0]]
