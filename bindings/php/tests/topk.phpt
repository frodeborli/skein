--TEST--
topk(): the k largest or smallest along an axis, stable ties, NaN, integers, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\topk;

function T(array $v, array $shape, DType $dt = DType::Float32) { return Buffer::fromString(pack($dt === DType::Float32 ? 'g*' : 'q*', ...$v))->view($dt, $shape); }
function fmt($v) { return is_array($v) ? '[' . implode(',', array_map('fmt', $v)) . ']' : (is_float($v) && is_nan($v) ? 'NAN' : (is_float($v) && is_infinite($v) ? ($v > 0 ? 'INF' : '-INF') : json_encode($v))); }
function run($e) { return fmt((new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => $e])), [])[0]->jsonSerialize()); }

$x = T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]);
[$v, $i] = topk($x, 2);
echo run($v), ' ', run($i), "\n";
[$v, $i] = topk($x, 2, 1, false);                       // the smallest: ties (the two 1s) by the lower index
echo run($v), ' ', run($i), "\n";
[$v, $i] = topk($x, 1, 0);                              // along the first axis
echo run($v), ' ', run($i), "\n";
[$v, $i] = topk(T([2, 2, 2, 1, 2], [5]), 4);
echo run($v), ' ', run($i), "\n";                       // ties: lower index first
[$v, $i] = topk(T([1, NAN, 3, INF, -INF], [5]), 3);     // NaN is the greatest
echo run($v), ' ', run($i), "\n";
[$v, $i] = topk(T([1, NAN, 3, INF, -INF], [5]), 2, -1, false);
echo run($v), ' ', run($i), "\n";
[$v, $i] = topk(T([5, -7, 5, 100], [4], DType::Int64), 3);
echo run($v), ' ', run($i), ' ', $v->dtype->name, ' ', $i->dtype->name, "\n";
[$v, $i] = topk($x, 0);
echo run($v), ' ', json_encode($v->shape->toArray()), "\n";
$in = new Input('x', DType::Float32, [null, 6]);
[$v, $i] = topk($in, 3);
echo $v->ndim, ' ', $v->shape[1], ' ', $v->op->value, ' ', $i->op->value, ' ', $i->dtype->name, "\n";
echo json_encode($v->attributes), "\n";
foreach ([fn() => topk($x, 5), fn() => topk($x, -1), fn() => topk($x, 1, 2), fn() => topk(T([1, 0], [2], DType::Float32)->buffer->view(DType::Bool, [2]), 1), fn() => topk(Skein\full([], 1.0), 1)] as $f) {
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
