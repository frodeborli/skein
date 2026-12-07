--TEST--
(ternary round 5) parameter and constant folding: a part of a graph that only reads read-only weights and constants (an arange, a take of a weight by a fixed index) is computed once, as a weight of its own: it is not in the plan's operations and is not computed again at later runs or by another graph of the same weights; its values are bit for bit those of the same graph unfolded (the weights writable, which never folds); the placement counts the folded weight (64 KB), not the weight it was taken from (1 MB)
--SKIPIF--
<?php if (!extension_loaded('skein') || getenv('SKEIN_NO_FOLD')) die('skip'); ?>
--ENV--
SKEIN_FOLD_CACHE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Arange, Cast, Graph, Input, MatMul, Take};

$ro = fn(Tensor $t) => $t->buffer->readOnly()->view($t->dtype, $t->shape->toArray());   // a weight as a model file maps it
$wv = array_map(fn($i) => array_map(fn($j) => ($i * 64 + $j) % 251 - 125.25, range(0, 63)), range(0, 255));
$order = [3, 1, 0, 2, 255, 128, 7, 6, 5, 4, 200, 100, 50, 25, 12, 9];
function graph(Tensor $w, Tensor $idx, bool $positionsIn = false): Graph
{
    $x = new Input('x', DType::Float32, [2, 16]);
    $pos = new Cast(($positionsIn ? new Input('z', DType::Int64, [64]) : new Arange(64)) * 2 + 1, DType::Float32);   // an index-only part (or the same from an input)
    return new Graph(['y' => new MatMul($x, new Take($w, $idx, 0)) * 0.5 + $pos]);   // a take of a weight by a fixed index
}
$w = Tensor::fromArray($wv, DType::Float32);
$idx = Tensor::fromArray($order, DType::Int64);
$x = Tensor::fromArray([range(1, 16), range(-8, 7)], DType::Float32);
$p = Skein\Project::default();

$folded = graph($ro($w), $ro($idx));
$before = $p->stats($folded)['fold_evaluations'];
for ($i = 0; $i < 3; $i++) $a = $p->compute($folded, ['x' => $x])[0];
$s = $p->stats($folded);
echo 'parts computed for 3 runs: ', $s['fold_evaluations'] - $before, "\n";
$plan = end($s['plans']);
echo 'folded weights in the plan: ', $plan['folded'], ', runs ', $plan['runs'], "\n";

$again = graph($ro($w), $ro($idx));   // another graph of the same weights: the parts are the same, computed already
$p->compute($again, ['x' => $x]);
echo 'parts computed for another graph of the same weights: ', $p->stats($again)['fold_evaluations'] - $s['fold_evaluations'], "\n";

$plain = graph($w, $idx, true);   // writable weights (they may change between runs) and the positions as an input: nothing folds
$b = $p->compute($plain, ['x' => $x, 'z' => Tensor::fromArray(range(0, 63), DType::Int64)])[0];
$u = $p->stats($plain);
echo 'unfolded: folded weights ', end($u['plans'])['folded'], ', more operations than folded: ', var_export(end($u['plans'])['operations'] > $plan['operations'], true), "\n";
$host = fn(Tensor $t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->buffer->toString();
var_dump($host($a) === $host($b));

// a cast of a reordered 16-bit weight (Qwen3.5's tiled heads) and a transposed one: folded on their bytes, the same bits as unfolded
$bf = Tensor::fromArray($wv, DType::Float32)->convert(DType::BFloat16);
$cg = fn(Tensor $t, Tensor $i) => new Graph(['y' => new MatMul(new Input('x', DType::Float16, [2, 16]), new Cast(new Take($t, $i, 0), DType::Float16)),
    'z' => new MatMul(new Input('x2', DType::Float16, [2, 64]), new Cast(new Skein\Permute(new Take($t, $i, 0), [1, 0]), DType::Float16))]);
$x16 = $x->convert(DType::Float16);
$x2 = Tensor::fromArray([range(0, 63), range(-32, 31)], DType::Float16);
[$c1, $d1] = $p->compute($cg($ro($bf), $ro($idx)), ['x' => $x16, 'x2' => $x2]);
[$c2, $d2] = $p->compute($cg($bf, $idx), ['x' => $x16, 'x2' => $x2]);
var_dump($host($c1) === $host($c2) && $host($d1) === $host($d2));

// the placement counts the folded weight: 16 rows of 1024 Float32 (64 KB), not the table of 256 rows they are taken from (1 MB)
$big = Tensor::fromArray(array_fill(0, 256, array_fill(0, 1024, 0.5)), DType::Float32);
$g = fn(Tensor $t, Tensor $i) => new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, 16]), new Take($t, $i, 0))]);
$pr = new Skein\Project(backend: 'reference');
foreach (['folded' => [$ro($big), $ro($idx)], 'writable' => [$big, $idx]] as $what => [$t, $i])
    echo "$what: placement weights ", round($pr->placement($g($t, $i))['stages'][0]['weights'] / 1024), " KB\n";
?>
--EXPECT--
parts computed for 3 runs: 2
folded weights in the plan: 2, runs 3
parts computed for another graph of the same weights: 0
unfolded: folded weights 0, more operations than folded: true
bool(true)
bool(true)
folded: placement weights 64 KB
writable: placement weights 1024 KB
