--TEST--
topk(): the k largest or smallest along an axis, stable ties, NaN, integers, errors
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\Full;

function T(array $v, array $shape, DType $dt = DType::Float32) { return Buffer::fromString(pack($dt === DType::Float32 ? 'g*' : 'q*', ...$v))->view($dt, $shape); }
function fmt($v) { return is_array($v) ? '[' . implode(',', array_map('fmt', $v)) . ']' : (is_float($v) && is_nan($v) ? 'NAN' : (is_float($v) && is_infinite($v) ? ($v > 0 ? 'INF' : '-INF') : json_encode($v))); }
function run($e) { return fmt((new Skein\Project(backend: 'reference'))->compute((new Graph(['y' => $e])), [])[0]->jsonSerialize()); }

$x = T([3, 1, 4, 1, 5, 9, 2, 6], [2, 4]);
[$v, $i] = (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 2));
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 2, 1, false));                       // the smallest: ties (the two 1s) by the lower index
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 1, 0));                              // along the first axis
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 4)))(T([2, 2, 2, 1, 2], [5]));
echo run($v), ' ', run($i), "\n";                       // ties: lower index first
[$v, $i] = (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 3)))(T([1, NAN, 3, INF, -INF], [5]));     // NaN is the greatest
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 2, -1, false)))(T([1, NAN, 3, INF, -INF], [5]));
echo run($v), ' ', run($i), "\n";
[$v, $i] = (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 3)))(T([5, -7, 5, 100], [4], DType::Int64));
echo run($v), ' ', run($i), ' ', $v->dtype->name, ' ', $i->dtype->name, "\n";
[$v, $i] = (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 0));
echo run($v), ' ', json_encode($v->shape->toArray()), "\n";
$in = new Input('x', DType::Float32, [null, 6]);
[$v, $i] = (fn($t) => [$t, $t->indices])(new Skein\Topk($in, 3));
echo $v->ndim, ' ', $v->shape[1], ' ', $v->op->value, ' ', $i->op->value, ' ', $i->dtype->name, "\n";
echo json_encode($v->attributes), "\n";
foreach ([fn() => (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 5)), fn() => (fn($t) => [$t, $t->indices])(new Skein\Topk($x, -1)), fn() => (fn($t) => [$t, $t->indices])(new Skein\Topk($x, 1, 2)), fn() => (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 1)))(T([1, 0], [2], DType::Float32)->buffer->view(DType::Bool, [2])), fn() => (fn($t) => (fn($t) => [$t, $t->indices])(new Skein\Topk($t, 1)))(new Full([], 1.0))] as $f) {
    try { $f(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), "\n"; }
}
// one node of two results: the object is the values, ->indices the same object on every read; gradients flow through the values
$tk = new Skein\Topk($x, 2);
echo json_encode([$tk->values === $tk, $tk->indices === $tk->indices, $tk->indices->op === Skein\Op::Topk, class_exists('Skein\\TopkValues'), class_exists('Skein\\TopkIndices')]), ' ', array_keys($tk->results) === ['values', 'indices'] ? 'values, indices' : '?', "\n";
$xi = new Input('xi', DType::Float32, [4]);
echo fmt(Skein\grad(new Skein\Sum(new Skein\Topk($xi, 2) * 1.0), ['xi' => $xi])['xi']->compute(['xi' => T([3, 1, 2, 5], [4])])->toArray()), "\n";
// batching: the one node keeps the rows of a batch apart (regression: the named topk was "not known to keep the rows of a batch apart"); along the batch axis it does not
$xb = new Input('xb', DType::Float32, ['batch', 4]);
foreach ([new Skein\Topk($xb, 2), (new Skein\Topk($xb, 2))->indices, new Skein\Topk($xb, 1, 0)] as $y) {
    $gb = new Graph(['y' => $y]);
    $pb = new Skein\Project(backend: 'reference');
    $pb->compute($gb, ['xb' => T([1, 2, 3, 4, 5, 6, 7, 8], [2, 4])]);
    $st = $pb->stats($gb)['batching'];
    echo json_encode($st['enabled']), ' ', $st['reason'] ?? '', "\n";
}
// one sort for both results (the reference backend): the values and the indices together take about the time of the values alone (two sorts: twice)
$xs = new Input('xs', DType::Float32, [4, 200000]);
$xsv = T(array_map(fn($i) => sin($i * 1.7), range(0, 799999)), [4, 200000]);
$ps = new Skein\Project(backend: 'reference');
$ts = new Skein\Topk($xs, 5);
[$one, $both] = [new Graph(['v' => $ts]), new Graph(['v' => $ts, 'i' => $ts->indices])];
$best = function ($g) use ($ps, $xsv) { $b = INF; for ($r = 0; $r < 3; $r++) { $t0 = hrtime(true); $ps->compute($g, ['xs' => $xsv]); $b = min($b, hrtime(true) - $t0); } return $b; };
$best($one); $best($both);
$ratio = $best($both) / $best($one);
echo $ratio < 1.5 ? "one sort\n" : sprintf("values and indices take %.2fx the values alone\n", $ratio);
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
2 3 topk topk Int64
{"k":3,"axis":1,"largest":true}
ValueError
ValueError
ValueError
TypeError
ValueError
[true,true,true,false,false] values, indices
[1,0,0,1]
true 
true 
false topk: topk along the batch axis
one sort
