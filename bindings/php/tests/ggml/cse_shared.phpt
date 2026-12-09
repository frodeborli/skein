--TEST--
ggml: common subexpressions (compiler round 2): a cast of the same positions made once per layer (a recipe's layers each write cast(positions)) is one node of the plan, as a graph that shares the cast by hand; equal nodes of other attributes (another dtype) or of a constant's value stay apart; the values as the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Cast, Mul, Add};
$pos = new Input('pos', DType::Int64, ['seq']);
$x = new Input('x', DType::Float32, ['seq']);
$layers = function (bool $shared) use ($pos, $x) {
    $c = new Cast($pos, DType::Float32);
    $y = $x;
    for ($l = 0; $l < 4; $l++) $y = new Add(new Mul($y, $shared ? $c : new Cast($pos, DType::Float32)), 1.0 + $l);
    return $y;
};
$in = ['pos' => Buffer::fromString(pack('q*', 3, 4, 5))->view(DType::Int64, [3]), 'x' => Buffer::fromString(pack('g*', 0.5, -1.0, 2.0))->view(DType::Float32, [3])];
$nodes = function (Graph $g) use ($in) { $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']); $r = $p->compute($g, $in); return [$p->stats($g)['plans'][0]['backend_info']['nodes'], $r]; };
[$a, $ra] = $nodes(new Graph(['y' => $layers(false)]));
[$b, $rb] = $nodes(new Graph(['y' => $layers(true)]));
$ref = (new Project(backend: 'reference'))->compute(new Graph(['y' => $layers(false)]), $in);
echo $a === $b ? "one cast: $a nodes as shared by hand\n" : "not shared: $a nodes, by hand $b\n";
echo reset($ra)->to(CpuDevice::get())->buffer->toString() === reset($ref)->buffer->toString() ? "as the reference\n" : "differs from the reference\n";
// another dtype, and two constants of different values: apart
$g = new Graph(['a' => new Add(new Cast($pos, DType::Float32), 1.0), 'b' => new Add(new Cast($pos, DType::Float16), 2.0)]);
$r = (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($g, ['pos' => $in['pos']]);
[$ta, $tb] = array_values($r);
echo implode(' ', unpack('g*', $ta->to(CpuDevice::get())->buffer->toString())), ' / ', implode(' ', array_map(fn($v) => (string)$v, $tb->to(CpuDevice::get())->toArray())), "\n";
?>
--EXPECTF--
one cast: %d nodes as shared by hand
as the reference
4 5 6 / 5 6 7
