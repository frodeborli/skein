--TEST--
scatter_add: functional, duplicates accumulate, the gradient of take
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use Skein\{Full, ScatterAdd, Take};

$x = T(DType::Float32, [3, 2], [1, 2, 3, 4, 5, 6]);
$u = T(DType::Float32, [2, 2], [10, 20, 30, 40]);
echo C(new ScatterAdd($x, T(DType::Int64, [2], [0, 2]), $u)), C(new ScatterAdd($x, T(DType::Int32, [2], [1, 1]), $u)), C(new ScatterAdd($x, T(DType::Int8, [2], [-1, 0]), $u)), "\n";
echo C(new ScatterAdd($x, T(DType::Int64, [2], [1, 0]), T(DType::Float32, [3, 2], [1, 2, 3, 4, 5, 6]), 1)), C(new ScatterAdd($x, T(DType::Int64, [1], [1]), T(DType::Float32, [3, 1], [100, 100, 100]), -1)), "\n";
echo C(new ScatterAdd($x, T(DType::Int64, [], [2]), T(DType::Float32, [2], [7, 8]))), C(new ScatterAdd($x, T(DType::Int64, [0]), T(DType::Float32, [0, 2]))), C(new ScatterAdd($x, T(DType::UInt8, [2, 1], [0, 1]), T(DType::Float32, [2, 1, 2], [1, 1, 1, 1]))), "\n";
echo C(new ScatterAdd(T(DType::Int8, [2], [100, 1]), T(DType::Int64, [2], [0, 0]), T(DType::Int8, [2], [20, 20]))), C(new ScatterAdd(T(DType::Float16, [2], [1, 1]), T(DType::Int64, [3], [0, 0, 1]), T(DType::Float16, [3], [0.5, 0.25, 2]))), C(new ScatterAdd(T(DType::Complex64, [1], [[1.0, 1.0]]), T(DType::Int64, [1], [0]), T(DType::Complex64, [1], [[0.5, -1.0]]))), "\n";
// the gradient of take: scatter_add of the output gradient into zeros
$idx = T(DType::Int64, [4], [2, 0, 2, 1]);
$taken = new Take($x, $idx);
$grad = new ScatterAdd(new Full([3, 2], 0.0, DType::Float32), $idx, new Full([4, 2], 1.0, DType::Float32));
echo shape($taken), C($grad), "\n";
$e = new ScatterAdd($x, $idx, T(DType::Float32, [4, 2]));
echo $e->op->name, ' ', $e->dtype->name, shape($e), ' ', json_encode($e->attributes), count($e->operands), "\n";
// symbolic
$xi = new Input('x', DType::Float32, [null, 2]);
$ii = new Input('i', DType::Int64, [null]);
$ui = new Input('u', DType::Float32, [null, 2]);
$s = new ScatterAdd($xi, $ii, $ui);
echo shape($s), C($s, ['x' => $x, 'i' => T(DType::Int64, [2], [2, 2]), 'u' => $u]), E(fn() => $s->compute(['x' => $x, 'i' => T(DType::Int64, [2], [2, 3]), 'u' => $u])), "\n";
echo E(fn() => $s->compute(['x' => $x, 'i' => T(DType::Int64, [3], [0, 1, 2]), 'u' => $u])), "\n";
echo E(fn() => new ScatterAdd($x, T(DType::Float32, [1]), $u)), "\n", E(fn() => new ScatterAdd($x, T(DType::Int64, [1], [0]), T(DType::Float64, [1, 2]))), "\n", E(fn() => new ScatterAdd($x, T(DType::Int64, [1], [0]), T(DType::Float32, [2, 2]))), "\n", E(fn() => new ScatterAdd($x, T(DType::Int64, [1], [0]), T(DType::Float32, [1, 2]), 2)), "\n", E(fn() => new ScatterAdd(T(DType::Bool, [2]), T(DType::Int64, [1], [0]), T(DType::Bool, [1]))), "\n", E(fn() => new ScatterAdd(T(DType::Float32, []), 0, 1.0)), "\n", E(fn() => (new ScatterAdd($x, T(DType::Int64, [1], [3]), T(DType::Float32, [1, 2])))->compute()), "\n";
--EXPECT--
Float32[[11.0,22.0],[3.0,4.0],[35.0,46.0]]Float32[[1.0,2.0],[43.0,64.0],[5.0,6.0]]Float32[[31.0,42.0],[3.0,4.0],[15.0,26.0]]
Float32[[3.0,3.0],[7.0,7.0],[11.0,11.0]]Float32[[1.0,102.0],[3.0,104.0],[5.0,106.0]]
Float32[[1.0,2.0],[3.0,4.0],[12.0,14.0]]Float32[[1.0,2.0],[3.0,4.0],[5.0,6.0]]Float32[[2.0,3.0],[4.0,5.0],[5.0,6.0]]
Int8[-116,1]Float16[1.75,3.0]Complex64[[1.5,0.0]]
[4,2]Float32[[1.0,1.0],[1.0,1.0],[2.0,2.0]]
ScatterAdd Float32[3,2] {"axis":0}3
[?,2]Float32[[1.0,2.0],[3.0,4.0],[45.0,66.0]]ValueError: scatter_add(): index 3 is out of bounds for axis 0 with size 3
ValueError: scatter_add(): the updates have shape [2, 2] but take(x, indices, axis) has shape [3, 2]
TypeError: scatter_add(): the indices must be integers, got Float32; cast() them to Int64 (cast($i, DType::Int64))
TypeError: scatter_add(): the updates are Float64 but the tensor is Float32; cast() the updates to Float32 (cast($u, DType::Float32))
ValueError: scatter_add(): the updates have shape [2, 2] but take(x, indices, axis) has shape [1, 2]
ValueError: Skein\ScatterAdd::__construct(): Argument #4 ($axis) axis 2 is out of bounds for a tensor of 2 dimensions
TypeError: scatter_add() is not defined for bool tensors; cast() them to a number first (cast($x, DType::Int32))
TypeError: scatter_add(): the updates are Float64 but the tensor is Float32; cast() the updates to Float32 (cast($u, DType::Float32))
ValueError: scatter_add(): index 3 is out of bounds for axis 0 with size 3
