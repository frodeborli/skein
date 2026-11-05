--TEST--
topk() on onnxruntime (ONNX TopK) agrees with the reference backend: ties by position, NaN greatest, signed zeros, integers, float16, both directions
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\Graph;
use function Skein\{topk, cast};

function T(array $v, array $shape, DType $dt = DType::Float32) { return Buffer::fromString(pack($dt === DType::Float32 ? 'g*' : 'q*', ...$v))->view($dt, $shape); }
function fmt($v) { return is_array($v) ? '[' . implode(',', array_map('fmt', $v)) . ']' : (is_float($v) && is_nan($v) ? 'NAN' : (is_float($v) && is_infinite($v) ? ($v > 0 ? 'INF' : '-INF') : json_encode($v))); }
$cases = [
    [T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]), 2, 1, true],
    [T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]), 3, 1, false],
    [T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]), 1, 0, true],
    [T([2, 2, 2, 1, 2], [5]), 4, -1, true],
    [T([1, NAN, 3, 7, -INF], [5]), 3, -1, true],
    [T([1, NAN, 3, 7, -INF], [5]), 2, -1, false],
    [T([5, -7, 5, 100], [4], DType::Int64), 3, 0, true],
    [T([0.0, -0.0, 0.0, -0.0], [4]), 2, 0, true],
    [cast(T([0.5, 2.5, 1.5, 2.5], [4]), DType::Float16), 3, 0, true],
];
foreach ($cases as $n => [$x, $k, $ax, $l]) {
    [$v, $i] = topk($x, $k, $ax, $l);
    $g = new Graph(['v' => $v, 'i' => $i]);
    $a = $g->withBackend('reference')->compute([]);
    $b = $g->withBackend('onnxruntime')->compute([]);
    echo $n, ': ', fmt($a[0]->jsonSerialize()) === fmt($b[0]->jsonSerialize()) && fmt($a[1]->jsonSerialize()) === fmt($b[1]->jsonSerialize()) && $a[0]->dtype === $b[0]->dtype ? 'same' : 'DIFFERENT ' . fmt($a[0]->jsonSerialize()) . ' ' . fmt($b[0]->jsonSerialize()), "\n";
}
?>
--EXPECT--
0: same
1: same
2: same
3: same
4: same
5: same
6: same
7: same
8: same
