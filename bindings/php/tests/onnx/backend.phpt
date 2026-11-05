--TEST--
onnxruntime backend: primitives agree with the reference backend; fallbacks; options
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{DType, Tensor};
use Skein\{Graph, Input};
use function Skein\{add, sub, mul, div, pow, floor_divide, remainder, maximum, less, equal, where, cast, sum, max, prod, matmul, reshape, permute_dims, slice, pad, flip, update_slice, take, scatter_add, arange, full, neg, exp, sqrt, bitwise_and, bitwise_left_shift, bitwise_right_shift};

echo implode(',', array_keys(Skein\backends())), "\n";

/** Both backends must give the same dtype, shape and values */
function same(string $name, Skein\Expression $e, array $in = []): void
{
    $g = new Graph(['r' => $e]);
    $a = $g->withBackend('reference')->compute($in)[0];
    try {
        $b = $g->withBackend('onnxruntime')->compute($in)[0];
    } catch (ValueError $e) {
        echo $name, ": not supported by onnxruntime, the reference backend runs it\n";
        return;
    }
    $ok = S($a) === S($b);
    echo $name, ': ', $ok ? 'ok' : "MISMATCH\n  reference   " . S($a) . "\n  onnxruntime " . S($b), "\n";
}

$i = T(DType::Int32, [6], [7, -7, 7, -7, 0, 5]);
$j = T(DType::Int32, [6], [2, 2, -2, -2, 3, 0]);
same('floor_divide ints (rounding, division by zero)', floor_divide($i, $j));
same('remainder ints (sign of the divisor, zero divisor)', remainder($i, $j));
$f = T(DType::Float32, [6], [7.5, -7.5, 7.5, -7.5, 0.0, 5.0]);
$g2 = T(DType::Float32, [6], [2.0, 2.0, -2.0, -2.0, 3.0, 0.0]);
same('floor_divide floats', floor_divide($f, $g2));
same('remainder floats', remainder($f, $g2));
same('div', div($i, $j));
same('pow floats', pow(sqrt(add(mul($f, $f), 1)), 1.5));
same('int overflow wraps (Int8)', mul(T(DType::Int8, [3], [100, -100, 7]), T(DType::Int8, [3], [3, 3, 3])));
same('Int64 min / -1', floor_divide(T(DType::Int64, [2], [PHP_INT_MIN, 5]), T(DType::Int64, [2], [-1, -1])));
same('shifts', bitwise_left_shift(T(DType::UInt8, [3], [1, 128, 255]), T(DType::UInt8, [3], [3, 1, 8])));
same('bitwise', bitwise_and(T(DType::UInt16, [3], [0xff0f, 3, 5]), T(DType::UInt16, [3], [0x0ff0, 1, 4])));
same('bool', where(less($i, $j), true, false));
same('maximum nan', maximum(T(DType::Float32, [3], [1.0, NAN, 3.0]), T(DType::Float32, [3], [2.0, 2.0, NAN])));
same('cast float -> Int8 wraps', cast(T(DType::Float32, [4], [1.9, -1.9, 200.5, 300.7]), DType::Int8));
same('cast Int32 -> UInt8', cast(T(DType::Int32, [3], [300, -1, 128]), DType::UInt8));
same('cast to Float16', cast(T(DType::Float32, [3], [0.1, 65519.0, 70000.0]), DType::Float16));
same('BFloat16 movement', reshape(cast(T(DType::Float32, [4], [1.0, 2.0, 3.5, 4.0]), DType::BFloat16), [2, 2]));
same('sum', sum(T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6]), axis: 1));
same('max', max(T(DType::Int16, [2, 3], [1, -2, 3, 4, 5, -6]), axis: 0));
same('prod ints (falls back)', prod(T(DType::Int32, [3], [1, 2, 3])));
same('matmul', matmul(T(DType::Float32, [2, 3], [1, 2, 3, 4, 5, 6]), T(DType::Float32, [3, 2], [1, 0, 0, 1, 1, 1])));
same('matmul batch broadcast', matmul(T(DType::Float64, [2, 1, 2, 2], range(1, 8)), T(DType::Float64, [3, 2, 2], range(1, 12))));
same('slice negative step', slice(T(DType::Float32, [5], [1, 2, 3, 4, 5]), [[null, null, -2]]));
same('pad', pad(T(DType::Int32, [2, 2], [1, 2, 3, 4]), [[1, 0], [0, 2]], 9));
same('flip', flip(T(DType::Int8, [2, 3], [1, 2, 3, 4, 5, 6]), 1));
same('update_slice', update_slice(T(DType::Float32, [3, 3], range(0, 8)), T(DType::Float32, [1, 2], [-1, -2]), [1, 1]));
same('take', take(T(DType::Float32, [3, 2], [1, 2, 3, 4, 5, 6]), T(DType::Int64, [2], [2, -1]), axis: 0));
same('scatter_add', scatter_add(T(DType::Float32, [4], [0, 0, 0, 0]), T(DType::Int64, [3], [1, 1, 3]), T(DType::Float32, [3], [1, 2, 3])));
same('arange', arange(2, 11, 3));
same('full', full([2, 2], 7, DType::Int16));
same('mixed scalar', add(mul($f, 2), 1.5));
$x = new Input('x', DType::Float32, [null]);
$n = new Input('n', DType::Int64, []);
same('dynamic shape + run-time scalar', reshape(add($x, $n), [$x->shape[0], 1]), ['x' => T(DType::Float32, [3], [1, 2, 3]), 'n' => T(DType::Int64, [], [5])]);

// what the backend does not do falls back to the reference backend; naming it is an error
$u = T(DType::UInt64, [2], [1, 2]);
echo S(add($u, $u)->compute()), "\n";
echo E(fn() => (new Graph(['r' => add($u, $u)]))->withBackend('onnxruntime')->compute([])), "\n";
// errors are the reference backend's
echo E(fn() => (new Graph(['r' => update_slice(T(DType::Float32, [2], [1, 2]), T(DType::Float32, [2], [1, 2]), [1])]))->withBackend('onnxruntime')->compute([])), "\n";
echo E(fn() => (new Graph(['r' => take(T(DType::Float32, [2], [1, 2]), T(DType::Int64, [1], [5]), axis: 0)]))->withBackend('onnxruntime')->compute([])), "\n";
echo E(fn() => (new Graph(['r' => max(T(DType::Float32, [0], []), axis: 0)]))->withBackend('onnxruntime')->compute([])), "\n";
// options
echo E(fn() => (new Graph(['r' => neg($f)]))->withBackend('onnxruntime', ['optimization' => 'x'])->compute([])), "\n";
echo E(fn() => (new Graph(['r' => neg($f)]))->withBackend('onnxruntime', ['providers' => ['cpu'], 'threads' => 2, 'optimization' => 'extended'])->compute([])[0]), "\n";
// empty tensors
echo E(fn() => (new Graph(['r' => add(T(DType::Float32, [0, 3]), 1)]))->withBackend('onnxruntime')->compute([])[0]), "\n";
// a tensor that is empty at run time is the reference backend's
$z = new Input('z', DType::Float32, [null, 3]);
echo S((new Graph(['r' => add($z, 1)]))->withBackend('onnxruntime')->compute(['z' => T(DType::Float32, [0, 3])])[0]), "\n";
--EXPECT--
onnxruntime,reference
floor_divide ints (rounding, division by zero): ok
remainder ints (sign of the divisor, zero divisor): ok
floor_divide floats: ok
remainder floats: ok
div: ok
pow floats: ok
int overflow wraps (Int8): ok
Int64 min / -1: ok
shifts: not supported by onnxruntime, the reference backend runs it
bitwise: ok
bool: ok
maximum nan: ok
cast float -> Int8 wraps: ok
cast Int32 -> UInt8: ok
cast to Float16: ok
BFloat16 movement: ok
sum: ok
max: ok
prod ints (falls back): not supported by onnxruntime, the reference backend runs it
matmul: ok
matmul batch broadcast: ok
slice negative step: ok
pad: ok
flip: ok
update_slice: ok
take: ok
scatter_add: ok
arange: ok
full: ok
mixed scalar: ok
dynamic shape + run-time scalar: ok
UInt64[2,4]
ValueError: Backend 'onnxruntime' cannot run this graph: UInt64 arithmetic
ValueError: update_slice(): the region does not fit axis 0 (length 2)
ValueError: take(): index 5 is out of bounds for axis 0 with size 2
ValueError: max(): zero-size tensor to a reduction that has no identity
ValueError: optimization must be 'disabled', 'basic', 'extended' or 'all'
Float32[-7.5,7.5,-7.5,7.5,-0.0,-5.0]
ValueError: Backend 'onnxruntime' cannot run this graph: a tensor with a zero-length dimension (the reference backend defines those)
Float32[]
