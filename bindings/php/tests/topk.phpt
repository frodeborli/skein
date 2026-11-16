--TEST--
topk(): the k largest or smallest along an axis, stable ties, NaN, integers, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\Full;

function T(array $v, array $shape, DType $dt = DType::Float32) { return Buffer::fromString(pack($dt === DType::Float32 ? 'g*' : 'q*', ...$v))->view($dt, $shape); }
function fmt($v) { return is_array($v) ? '[' . implode(',', array_map('fmt', $v)) . ']' : (is_float($v) && is_nan($v) ? 'NAN' : (is_float($v) && is_infinite($v) ? ($v > 0 ? 'INF' : '-INF') : json_encode($v))); }
function run($e) { return fmt((new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => $e])), [])[0]->jsonSerialize()); }

$x = T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]);
[$v, $i] = [new Skein\TopkValues($x, 2), new Skein\TopkIndices($x, 2)];
echo run($v), ' ', run($i), "\n";
[$v, $i] = [new Skein\TopkValues($x, 2, 1, false), new Skein\TopkIndices($x, 2, 1, false)];                       // the smallest: ties (the two 1s) by the lower index
echo run($v), ' ', run($i), "\n";
[$v, $i] = [new Skein\TopkValues($x, 1, 0), new Skein\TopkIndices($x, 1, 0)];                              // along the first axis
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => [new Skein\TopkValues($t, 4), new Skein\TopkIndices($t, 4)])(T([2, 2, 2, 1, 2], [5]));
echo run($v), ' ', run($i), "\n";                       // ties: lower index first
[$v, $i] = (fn($t) => [new Skein\TopkValues($t, 3), new Skein\TopkIndices($t, 3)])(T([1, NAN, 3, INF, -INF], [5]));     // NaN is the greatest
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => [new Skein\TopkValues($t, 2, -1, false), new Skein\TopkIndices($t, 2, -1, false)])(T([1, NAN, 3, INF, -INF], [5]));
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => [new Skein\TopkValues($t, 3), new Skein\TopkIndices($t, 3)])(T([5, -7, 5, 100], [4], DType::Int64));
echo run($v), ' ', run($i), ' ', $v->dtype->name, ' ', $i->dtype->name, "\n";
[$v, $i] = [new Skein\TopkValues($x, 0), new Skein\TopkIndices($x, 0)];
echo run($v), ' ', json_encode($v->shape->toArray()), "\n";
$in = new Input('x', DType::Float32, [null, 6]);
[$v, $i] = [new Skein\TopkValues($in, 3), new Skein\TopkIndices($in, 3)];
echo $v->ndim, ' ', $v->shape[1], ' ', $v->op->value, ' ', $i->op->value, ' ', $i->dtype->name, "\n";
echo json_encode($v->attributes), "\n";
foreach ([fn() => [new Skein\TopkValues($x, 5), new Skein\TopkIndices($x, 5)], fn() => [new Skein\TopkValues($x, -1), new Skein\TopkIndices($x, -1)], fn() => [new Skein\TopkValues($x, 1, 2), new Skein\TopkIndices($x, 1, 2)], fn() => (fn($t) => [new Skein\TopkValues($t, 1), new Skein\TopkIndices($t, 1)])(T([1, 0], [2], DType::Float32)->buffer->view(DType::Bool, [2])), fn() => (fn($t) => [new Skein\TopkValues($t, 1), new Skein\TopkIndices($t, 1)])(new Full([], 1.0))] as $f) {
    try { $f(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), "\n"; }
}
?>
--EXPECT--
[[4,3],[9,6]] [[2,0],[1,3]]
[[1,1],[2,5]] [[1,3],[2,0]]
[[5,9,4,6]] [[1,1,0,1]]
[2,2,2,2] [0,1,2,4]
[NAN,INF,3] [1,3,2]
[-INF,1] [4,0]
[100,5,5] [3,0,2] Int64 Int64
[[],[]] [2,0]
2 3 topk_values topk_indices Int64
{"k":3,"axis":1,"largest":true}
ValueError
ValueError
ValueError
TypeError
ValueError
