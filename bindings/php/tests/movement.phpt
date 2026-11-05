--TEST--
Movement primitives: reshape, permute_dims, broadcast_to, slice, pad, flip, update_slice, contiguous; strided inputs
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph};
use function Skein\{reshape, permute_dims, broadcast_to, slice, pad, flip, update_slice, contiguous};

$x = T(DType::Int32, [2, 3], [1, 2, 3, 4, 5, 6]);
echo C(reshape($x, [3, 2])), C(reshape($x, [6])), C(reshape($x, [-1, 2])), "\n";
echo C(reshape(T(DType::Int8, [1], [7]), [])), C(reshape(T(DType::Int8, [], [7]), [1, 1])), C(reshape(T(DType::Int8, [0, 3]), [3, 0])), "\n";
echo C(permute_dims($x, [1, 0])), C(permute_dims($x, [-1, 0])), C(permute_dims(T(DType::Int8, [1, 2, 3], [1, 2, 3, 4, 5, 6]), [2, 0, 1])), "\n";
echo C(broadcast_to(T(DType::Int32, [3], [1, 2, 3]), [2, 3])), C(broadcast_to(T(DType::Int32, [2, 1], [1, 2]), [2, 3])), C(broadcast_to(T(DType::Int32, [], [9]), [2])), C(broadcast_to(T(DType::Int32, [1], [9]), [0, 2])), "\n";
echo C(slice($x, [[0, 1]])), C(slice($x, [[null, null, -1]])), C(slice($x, [[0, 2, 1], [1, null, 2]])), C(slice($x, [[], [-2]])), "\n";
echo C(slice($x, [[1, 5], [-10, 10]])), C(slice($x, [[5, 9]])), C(slice($x, [[null, null, 1], [2, 0, -1]])), C(slice(T(DType::Int32, [5], [0, 1, 2, 3, 4]), [[-1, null, -2]])), C(slice(T(DType::Int32, [5], [0, 1, 2, 3, 4]), [[3, 0, -1]])), "\n";
echo C(pad($x, [[1, 0], [0, 2]])), C(pad($x, [[0, 0], [1, 1]], 9)), C(pad(T(DType::Float32, [2], [1, 2]), [[1, 1]], 0.5)), C(pad(T(DType::Bool, [1], [true]), [[1, 0]], true)), C(pad(T(DType::Int8, [], [3]), [])), "\n";
echo C(pad(T(DType::Int8, [0], []), [[2, 1]], 7)), "\n";
echo C(flip($x)), C(flip($x, 0)), C(flip($x, 1)), C(flip($x, [0, 1])), C(flip($x, -1)), C(flip($x, [])), C(flip(T(DType::Int8, [], [4]))), "\n";
echo C(update_slice($x, T(DType::Int32, [1, 2], [90, 91]), [1, 1])), C(update_slice($x, T(DType::Int32, [2, 3], [7, 7, 7, 7, 7, 7]), [0, 0])), C(update_slice($x, T(DType::Int32, [0, 3]), [2, 0])), "\n";
echo C(contiguous(permute_dims($x, [1, 0]))), "\n";
// strided and offset inputs
$buf = new Buffer(64);
$base = $buf->view(DType::Int32, 16);
for ($i = 0; $i < 16; $i++) $base[$i] = $i;
$v = $buf->view(DType::Int32, [2, 3], [5, 2], 4);   // element (i, j) = 1 + 5 i + 2 j
echo C($v), C(permute_dims($v, [1, 0])), C(reshape($v, [3, 2])), C(slice($v, [[null, null, -1], [1, 3]])), C(flip($v, 1)), "\n";
echo C(Skein\add($v, $v)), C(Skein\sum($v, 0)), "\n";
// the movement operations give fresh tensors: writing to the result does not touch the source
$r = reshape($v, [6])->compute();
$r[0] = 100;
echo $base[1], " ", $r->buffer === $v->buffer ? 'same buffer' : 'new buffer', "\n";
--EXPECT--
Int32[[1,2],[3,4],[5,6]]Int32[1,2,3,4,5,6]Int32[[1,2],[3,4],[5,6]]
Int87Int8[[7]]Int8[[],[],[]]
Int32[[1,4],[2,5],[3,6]]Int32[[1,4],[2,5],[3,6]]Int8[[[1,4]],[[2,5]],[[3,6]]]
Int32[[1,2,3],[1,2,3]]Int32[[1,1,1],[2,2,2]]Int32[9,9]Int32[]
Int32[[1,2,3]]Int32[[4,5,6],[1,2,3]]Int32[[2],[5]]Int32[[2,3],[5,6]]
Int32[[4,5,6]]Int32[]Int32[[3,2],[6,5]]Int32[4,2,0]Int32[3,2,1]
Int32[[0,0,0,0,0],[1,2,3,0,0],[4,5,6,0,0]]Int32[[9,1,2,3,9],[9,4,5,6,9]]Float32[0.5,1.0,2.0,0.5]Bool[true,true]Int83
Int8[7,7,7]
Int32[[6,5,4],[3,2,1]]Int32[[4,5,6],[1,2,3]]Int32[[3,2,1],[6,5,4]]Int32[[6,5,4],[3,2,1]]Int32[[3,2,1],[6,5,4]]Int32[[1,2,3],[4,5,6]]Int84
Int32[[1,2,3],[4,90,91]]Int32[[7,7,7],[7,7,7]]Int32[[1,2,3],[4,5,6]]
Int32[[1,4],[2,5],[3,6]]
Int32[[1,3,5],[6,8,10]]Int32[[1,6],[3,8],[5,10]]Int32[[1,3],[5,6],[8,10]]Int32[[8,10],[3,5]]Int32[[5,3,1],[10,8,6]]
Int32[[2,6,10],[12,16,20]]Int64[7,11,15]
1 new buffer
