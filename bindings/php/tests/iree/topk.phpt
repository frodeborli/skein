--TEST--
iree: topk on the CPU equals the reference backend: values and Int64 indices, ties keep the lower index, along the last and the first axis (IREE raises the sort to chlo.top_k, which takes Int32 positions: the module sorts with Int32 positions and converts the indices)
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Input, Graph};
use function Skein\topk;

mt_srand(7);
$n = 4096;
$v = array_map(fn() => mt_rand(0, 300) / 8, range(1, 3 * $n));   // many ties
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [3, $n]);
$in = new Input('x', DType::Float32, [3, $n]);
foreach ([[5, -1, true], [3, 0, true], [4, -1, false]] as [$k, $axis, $largest]) {
    [$tv, $ti] = topk($in, $k, $axis, $largest);
    $g = new Graph(['v' => $tv, 'i' => $ti]);
    $want = $g->withBackend('reference')->compute(['x' => $x]);
    $got = $g->withBackend('iree')->compute(['x' => $x]);
    echo "k=$k axis=$axis largest=", (int)$largest, ': values ', vals($got[0]) === vals($want[0]) ? 'equal' : 'DIFFER', ', indices ', $got[1]->dtype->name, ' ', vals($got[1]) === vals($want[1]) ? 'equal' : 'DIFFER', "\n";
}
?>
--EXPECT--
k=5 axis=-1 largest=1: values equal, indices Int64 equal
k=3 axis=0 largest=1: values equal, indices Int64 equal
k=4 axis=-1 largest=0: values equal, indices Int64 equal
