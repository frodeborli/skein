--TEST--
placement() with destinations (compiler round 16): the plan it makes is the program of the outputs asked for, in the order asked, as the run of the same destinations makes it. It was the program of every output in the graph's order, kept for the run: after placement() with the destinations in another order than the graph's outputs, computeInto() of the same destinations failed ("output 'update.bn1.running_mean' has shape [8, 1, 3, 3], but the tensor to write it to has shape [8]"), or wrote each result into another's tensor where the shapes agreed
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$x = Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
$in = new Input('x', DType::Float32, [2, 3]);
$y = Buffer::fromString(pack('g*', 2, 5))->view(DType::Float32, [2]);
$g = new Graph(['a' => $in * 2.0, 'b' => new Input('y', DType::Float32, [2]) * 3.0, 'c' => $in + 1.0]);   // [2, 3], [2], [2, 3]
$z = fn(array $shape) => (new Buffer(4 * array_product($shape)))->view(DType::Float32, $shape);
foreach ([['c', 'b', 'a'], ['b', 'a'], ['a', 'b', 'c']] as $order) {
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    $into = [];
    foreach ($order as $k) $into[$k] = $z($k === 'b' ? [2] : [2, 3]);
    $r = $p->placement($g, ['x' => $x, 'y' => $y], $into);
    try {
        $p->computeInto($g, $into, ['x' => $x, 'y' => $y]);
        echo implode(' ', $order), ': ', implode(' ', array_map(fn($k) => "$k=" . json_encode($into[$k]->toArray()), $order)), "\n";
    } catch (Throwable $e) {
        echo implode(' ', $order), ': ', get_class($e), ': ', $e->getMessage(), "\n";
    }
}
?>
--EXPECT--
c b a: c=[[2,3,4],[5,6,7]] b=[6,15] a=[[2,4,6],[8,10,12]]
b a: b=[6,15] a=[[2,4,6],[8,10,12]]
a b c: a=[[2,4,6],[8,10,12]] b=[6,15] c=[[2,3,4],[5,6,7]]
