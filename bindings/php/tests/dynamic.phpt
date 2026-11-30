--TEST--
Dynamic slice starts and update_slice (the pattern of a KV cache)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
function nm($i) { return $i instanceof Tensor ? 'tensor' : ($i->name ?? $i->op->name); }

use Skein\{Add, Slice, UpdateSlice};
// a dynamic start (and stop) is a 0-d integer tensor or expression
$x = T(DType::Int32, [5], [0, 1, 2, 3, 4]);
$pos = new Input('pos', DType::Int64, []);
$e = new Slice($x, [[$pos, 3]]);
echo shape($e), ' ', json_encode(array_map('nm', $e->operands)), ' ';
foreach ([0, 1, 2, 3, 4, 7, -1, -5, -9] as $p) echo C($e, ['pos' => T(DType::Int64, [], [$p])]);
echo "\n";
$f = new Slice($x, [[$pos, new Add($pos, 2)]]);
foreach ([0, 2, 3, 4, 9] as $p) echo C($f, ['pos' => T(DType::Int64, [], [$p])]);
echo ' ', shape($f), ' ', json_encode(array_map(fn($v) => is_object($v) ? $v->op->name : $v, $f->attributes['ranges'][0])), "\n";
$m = T(DType::Int32, [3, 4], [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
echo C(new Slice($m, [[T(DType::Int32, [], [1]), null], [2, T(DType::UInt8, [], [4])]])), C(new Slice($m, [[null, null, 2], [T(DType::Int8, [], [1])]])), "\n";
echo E(fn() => new Slice($x, [[T(DType::Int32, [1], [1]), 2]])), "\n", E(fn() => new Slice($x, [[1.5, 2]])), "\n";
// update_slice: a cache that grows (the pattern of a key-value cache)
$cache = T(DType::Float32, [4, 2]);
$step = new Input('step', DType::Float32, [1, 2]);
$p = new Input('p', DType::Int32, []);
$u = new UpdateSlice($cache, $step, [$p, 0]);
echo shape($u), $u->dtype->name, ' ', C($u, ['step' => T(DType::Float32, [1, 2], [7, 8]), 'p' => T(DType::Int32, [], [2])]), "\n";
echo json_encode($u->attributes['start'][1]), get_debug_type($u->attributes['start'][0]), ' ', json_encode(array_map('nm', $u->operands)), "\n";
// the update is functional: the source keeps its contents, and a chain of updates builds up
$state = $cache;
foreach ([0, 1, 2] as $k) {
    $state = new UpdateSlice($state, T(DType::Float32, [1, 2], [$k + 1, ($k + 1) * 10]), [$k, 0]);
}
echo C($state), ' ', S($cache), "\n";
echo C(new UpdateSlice($state, T(DType::Float32, [2, 1], [-1, -2]), [1, 1])), C(new UpdateSlice($state, T(DType::Float32, [4, 0]), [0, 2])), "\n";
echo preg_replace('/^ValueError: update_slice\(\): .*(does not fit|outside an axis).*$/s', 'ValueError: update_slice(): the region does not fit', E(fn() => (new UpdateSlice($cache, $step, [$p, 0]))->compute(['step' => T(DType::Float32, [1, 2]), 'p' => T(DType::Int32, [], [4])]))), "\n", preg_replace('/^ValueError: update_slice\(\): .*(does not fit|outside an axis).*$/s', 'ValueError: update_slice(): the region does not fit', E(fn() => (new UpdateSlice($cache, $step, [$p, 0]))->compute(['step' => T(DType::Float32, [1, 2]), 'p' => T(DType::Int32, [], [-1])]))), "\n", E(fn() => new UpdateSlice($cache, $step, [$p, 2])), "\n";   /* (computed starts: the class; each backend words where it found them) */
echo E(fn() => new UpdateSlice($cache, T(DType::Float32, [1, 2]), [T(DType::Int32, [2]), 0])), "\n", E(fn() => new UpdateSlice($cache, T(DType::Float32, [1, 2]), [1.5, 0])), "\n";
// the plan does not depend on the value of the position: one plan, many positions
$plan = new UpdateSlice(T(DType::Int32, [6]), $pe = new Input('v', DType::Int32, [2]), [$p]);
foreach ([0, 2, 4] as $q) echo C($plan, ['v' => T(DType::Int32, [2], [9, 9]), 'p' => T(DType::Int32, [], [$q])]);
echo "\n";
--EXPECT--
[?] ["Tensor","pos"] Int32[0,1,2]Int32[1,2]Int32[2]Int32[]Int32[]Int32[]Int32[]Int32[0,1,2]Int32[0,1,2]
Int32[0,1]Int32[2,3]Int32[3,4]Int32[4]Int32[] [?] ["Input","Add",1]
Int32[[7,8],[11,12]]Int32[[2,3,4],[10,11,12]]
ValueError: Skein\Slice::__construct(): Argument #2 ($ranges) a dynamic start or stop must be a 0-d tensor
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) start and stop must be int, null or a 0-d integer tensor, float given
[4,2]Float32 Float32[[0.0,0.0],[0.0,0.0],[7.0,8.0],[0.0,0.0]]
0Skein\Input ["Tensor","step","p"]
Float32[[1.0,10.0],[2.0,20.0],[3.0,30.0],[0.0,0.0]] Float32[[0.0,0.0],[0.0,0.0],[0.0,0.0],[0.0,0.0]]
Float32[[1.0,10.0],[2.0,-1.0],[3.0,-2.0],[0.0,0.0]]Float32[[1.0,10.0],[2.0,20.0],[3.0,30.0],[0.0,0.0]]
ValueError: update_slice(): the region does not fit
ValueError: update_slice(): the region does not fit
ValueError: update_slice(): the region does not fit axis 1 (length 2)
ValueError: Skein\UpdateSlice::__construct(): Argument #3 ($start) a dynamic position must be a 0-d tensor
TypeError: Skein\UpdateSlice::__construct(): Argument #3 ($start) must be a list of ints and 0-d integer tensors, float given
Int32[9,9,0,0,0,0]Int32[0,0,9,9,0,0]Int32[0,0,0,0,9,9]
