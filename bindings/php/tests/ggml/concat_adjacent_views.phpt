--TEST--
ggml (compiler 4): a concat of parts that lie side by side in one value (its slices in order, or strided slices each copied to be reshaped, as an attention gradient's packed dq, dk and dv are joined) is the view of the whole, no copy; parts out of order, or not adjacent, are copied as before; the values are the reference's in every case
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Concat, Graph, Input, Mul, Permute, Project, Reshape, Slice};
$dev = in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true) ? 'ggml-cuda:0' : (Skein\backends()['ggml'][0] ?? 'ggml-cpu:0');
$n = 4 * 6 * 3 * 8; $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.7);
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [4, 6, 3, 8]);
$X = new Mul(new Input('x', DType::Float32, [4, 6, 3, 8]), 2.0);   // (a computed value)
// a part per index of axis 2 (as an attention gradient's dq, dk and dv of a fused qkv lie), reshaped: [4, 6, 8], a copy of a strided slice
$part = fn($j) => new Reshape(new Slice($X, [[0, 4], [0, 6], [$j, $j + 1], [0, 8]]), [4, 6, 8]);
$cases = [
    'slices in order' => new Concat([new Slice($X, [[0, 4], [0, 2], [0, 3], [0, 8]]), new Slice($X, [[0, 4], [2, 6], [0, 3], [0, 8]])], 1),
    'slices out of order' => new Concat([new Slice($X, [[0, 4], [2, 6], [0, 3], [0, 8]]), new Slice($X, [[0, 4], [0, 2], [0, 3], [0, 8]])], 1),
    'not adjacent' => new Concat([new Slice($X, [[0, 4], [0, 2], [0, 3], [0, 8]]), new Slice($X, [[0, 4], [3, 6], [0, 3], [0, 8]])], 1),
    'strided parts reshaped' => new Concat([$part(0), $part(1), $part(2)], 2),
    'strided parts reshaped, out of order' => new Concat([$part(1), $part(0), $part(2)], 2),
];
foreach ($cases as $name => $e) {
    $g = new Graph(['y' => $e]);
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $got = $p->compute($g, ['x' => $x])[0]->to(CpuDevice::get())->toArray();
    $want = (new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]->toArray();
    $info = $p->stats($g)['plans'][0]['backend_info'];
    printf("%s: %s, %d concat nodes, %d copies of views\n", $name, $got == $want ? 'the reference\'s values' : 'DIFFERENT', $info['concat_nodes'] ?? -1, $info['view_copies'] ?? -1);
}
?>
--EXPECTF--
slices in order: the reference's values, 0 concat nodes, 0 copies of views
slices out of order: the reference's values, %d concat nodes, %d copies of views
not adjacent: the reference's values, %d concat nodes, %d copies of views
strided parts reshaped: the reference's values, 0 concat nodes, 0 copies of views
strided parts reshaped, out of order: the reference's values, %d concat nodes, %d copies of views
