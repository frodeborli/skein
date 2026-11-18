--TEST--
computeInto: results written into existing tensors, strided and aliasing destinations, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Add, Mul, Slice, Sum, UpdateSlice};

$x = new Input('x', DType::Float32, [4]);
$g = new Graph(['y' => new Mul($x, 2), 's' => new Sum($x), 'x2' => $x]);
$in = T(DType::Float32, [4], [1, 2, 3, 4]);
// plain
$y = T(DType::Float32, [4]);
$s = T(DType::Float32, []);
$g->computeInto(['y' => $y, 's' => $s], ['x' => $in]);
echo S($y), S($s), "\n";
// an output that is an input is copied; the order of the array decides nothing
$c = T(DType::Float32, [4]);
$g->computeInto(['x2' => $c], ['x' => $in]);
echo S($c), "\n";
// a strided destination: every other element of a longer tensor
$buf = new Buffer(8 * 4);
$wide = $buf->view(DType::Float32, [4], [2]);
$g->computeInto(['y' => $wide], ['x' => $in]);
echo S($buf->view(DType::Float32, [8])), "\n";
// in place: the destination is the input
$g->computeInto(['y' => $in], ['x' => $in]);
echo S($in), "\n";
// shifted in place: out[i] = x[i + 1] written over x itself (overlapping memory)
$sh = new Graph(['z' => new Slice($x, [[1, null]])]);
$v = T(DType::Float32, [4], [10, 20, 30, 40]);
$shifted = $v->buffer->view(DType::Float32, [3]);
$sh->computeInto(['z' => $shifted], ['x' => $v]);
echo S($v), "\n";
// a KV-cache style update: write new values at a position, the rest stays
$cache = new Input('c', DType::Float32, [6]);
$upd = new UpdateSlice($cache, T(DType::Float32, [2], [7, 8]), [2]);
$cv = T(DType::Float32, [6], [1, 2, 3, 4, 5, 6]);
(new Graph(['c2' => $upd]))->computeInto(['c2' => $cv], ['c' => $cv]);
echo S($cv), "\n";
// Expression::computeInto
$e = new Add($x, 1);
$o = T(DType::Float32, [4]);
$e->computeInto($o, ['x' => T(DType::Float32, [4], [0, 0, 0, 1])]);
echo S($o), "\n";
// errors
echo E(fn() => $g->computeInto(['y' => T(DType::Float64, [4])], ['x' => $in])), "\n";
echo E(fn() => $g->computeInto(['y' => T(DType::Float32, [5])], ['x' => $in])), "\n";
echo E(fn() => $g->computeInto(['nope' => $y], ['x' => $in])), "\n";
echo E(fn() => $g->computeInto(['y' => 3], ['x' => $in])), "\n";
$file = tempnam(sys_get_temp_dir(), 'ci');
file_put_contents($file, str_repeat("\0", 16));
echo E(fn() => $g->computeInto(['y' => Buffer::fromFile($file)->view(DType::Float32, [4])], ['x' => $in])), "\n";
unlink($file);
echo E(fn() => $e->computeInto(T(DType::Int8, [4]), ['x' => $in])), "\n";
echo E(fn() => $g->computeInto([], ['x' => $in])), "\n";
--EXPECT--
Float32[2.0,4.0,6.0,8.0]Float3210.0
Float32[1.0,2.0,3.0,4.0]
Float32[2.0,0.0,4.0,0.0,6.0,0.0,8.0,0.0]
Float32[2.0,4.0,6.0,8.0]
Float32[20.0,30.0,40.0,40.0]
Float32[1.0,2.0,7.0,8.0,5.0,6.0]
Float32[1.0,1.0,1.0,2.0]
ValueError: output 'y' is Float32, but the tensor to write it to is Float64
ValueError: output 'y' has shape [4], but the tensor to write it to has shape [5]
ValueError: Unknown output 'nope'
TypeError: computeInto(): a Graph's outputs map output names to Buffers\Tensor objects, int given
Error: output 'y' cannot be written: the buffer of the tensor is read-only
ValueError: output 'result' is Float32, but the tensor to write it to is Int8
null
