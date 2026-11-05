--TEST--
onnxruntime backend: computeInto() (destinations, aliasing with inputs, strided and in place) and _freeze()
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, mul, sum, update_slice};

$x = new Input('x', DType::Float32, [null]);
$g = (new Graph(['y' => add(mul($x, 2), 1), 's' => sum($x)]))->withBackend('onnxruntime');
$in = T(DType::Float32, [4], [1, 2, 3, 4]);

$y = T(DType::Float32, [4]);
$s = T(DType::Float32, []);
$g->computeInto(['y' => $y, 's' => $s], ['x' => $in]);
echo S($y), ' ', S($s), "\n";

$g->computeInto(['y' => $in], ['x' => $in]);   // over its own input
echo S($in), "\n";

$buf = new Buffer(8 * 4);   // every other element
$w = $buf->view(DType::Float32, [4], [2]);
$g->computeInto(['y' => $w], ['x' => T(DType::Float32, [4], [1, 1, 1, 1])]);
echo S($buf->view(DType::Float32, [8])), "\n";

// a window of the input is the destination: the result must not read what it already wrote
$zb = Buffer::fromString(pack('f*', 1, 2, 3, 4, 5, 6));
$z = $zb->view(DType::Float32, [6]);
$g2 = (new Graph(['y' => add(mul($x, 2), 0)]))->withBackend('onnxruntime');
$g2->computeInto(['y' => $zb->view(DType::Float32, [4], null, 4)], ['x' => $zb->view(DType::Float32, [4])]);
echo S($z), "\n";

// update_slice written over its operand (the KV cache pattern)
$c = new Input('c', DType::Float32, [1, 4]);
$u = new Input('u', DType::Float32, [1, 1]);
$g3 = (new Graph(['c2' => update_slice($c, $u, [0, 2])]))->withBackend('onnxruntime');
$cache = T(DType::Float32, [1, 4], [1, 2, 3, 4]);
$g3->computeInto(['c2' => $cache], ['c' => $cache, 'u' => T(DType::Float32, [1, 1], [9])]);
echo S($cache), "\n";

try {
    $g->computeInto(['y' => T(DType::Float32, [3])], ['x' => T(DType::Float32, [4], [1, 1, 1, 1])]);
} catch (ValueError $e) { echo "ValueError\n"; }
try {
    $g->computeInto(['nope' => $y], ['x' => $in]);
} catch (ValueError $e) { echo $e->getMessage(), "\n"; }

// _freeze: the same memory, read-only
$f = Skein\onnx\_freeze(T(DType::Float32, [2], [5, 6]));
echo S($f), ' ', var_export($f->buffer->isWritable(), true), "\n";
?>
--EXPECT--
Float32[3.0,5.0,7.0,9.0] Float3210.0
Float32[3.0,5.0,7.0,9.0]
Float32[3.0,0.0,3.0,0.0,3.0,0.0,3.0,0.0]
Float32[1.0,2.0,4.0,6.0,8.0,6.0]
Float32[[1.0,2.0,9.0,4.0]]
ValueError
Unknown output 'nope'
Float32[5.0,6.0] false
