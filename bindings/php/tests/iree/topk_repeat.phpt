--TEST--
iree: topk gives the same result on every run of its module on a GPU, after other modules ran (the positions it sorts in place were hoisted into a constant that IREE's CUDA code did not fill again once the memory was reused)
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); $g = false; foreach (Skein\iree\devices() as $d) if (in_array($d['kind'], ['cuda', 'vulkan'], true) && !str_contains($d['label'], 'llvmpipe')) $g = true; if (!$g || getenv('SKEIN_IREE_NO_GPU')) die('skip no GPU'); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{topk, take, scatter_add};

$ok = true;
foreach (Skein\iree\devices() as $d) {
    if (!in_array($d['kind'], ['cuda', 'vulkan'], true) || str_contains($d['label'], 'llvmpipe')) continue;
    $o = ['target' => $d['name']];
    $x = new Input('x', DType::Float32, [null, 8]);
    $in = ['x' => f32([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3], [2, 8])];
    $want = '[[[9,6,5],[9,9,8]],[[5,7,4],[4,6,3]]]';
    $g = new Graph(['v' => topk($x, 3)[0], 'i' => topk($x, 3)[1]]);
    $first = json_encode(array_map('vals', $g->withBackend('iree', $o)->compute($in)));
    $table = f32(range(0, 39), [10, 4]);
    $ids = new Input('ids', DType::Int64, [null]);
    (new Graph(['t' => take($table, $ids, 0), 's' => scatter_add($table, $ids, new Input('u', DType::Float32, [null, 4]))]))
        ->withBackend('iree', $o)->compute(['ids' => i64([3, 1, 3], [3]), 'u' => f32(range(1, 12), [3, 4])]);
    $again = json_encode(array_map('vals', $g->withBackend('iree', $o)->compute($in)));
    if ($first !== $want || $again !== $want) { $ok = false; echo "{$d['name']}: $first then $again\n"; }
}
echo $ok ? "same on every run\n" : "DIFFERS\n";
?>
--EXPECT--
same on every run
