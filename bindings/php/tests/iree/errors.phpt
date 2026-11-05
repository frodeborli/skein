--TEST--
iree: errors the program cannot raise itself are raised after the run; unsupported graphs say why
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{take, reshape, scatter_add, update_slice};

$x = new Input('x', DType::Float32, [null, 3]);
$i = new Input('i', DType::Int64, [null]);
$g = (new Graph(['y' => take($x, $i, 0)]))->withBackend('iree', ['target' => 'cpu']);
echo json_encode(vals($g->compute(['x' => f32(range(1, 6), [2, 3]), 'i' => i64([1, -1, 0], [3])])[0])), "\n";
try { $g->compute(['x' => f32(range(1, 6), [2, 3]), 'i' => i64([2], [1])]); } catch (ValueError $e) { echo get_class($e), ": ", $e->getMessage(), "\n"; }
$n = new Input('n', DType::Int64, []);
$g = (new Graph(['y' => update_slice($x, f32([9, 9, 9], [1, 3]), [$n, 0])]))->withBackend('iree', ['target' => 'cpu']);
echo json_encode(vals($g->compute(['x' => f32(range(1, 6), [2, 3]), 'n' => i64([1], [])])[0])), "\n";
try { $g->compute(['x' => f32(range(1, 6), [2, 3]), 'n' => i64([2], [])]); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
// out of range indices of a scatter must not write outside the tensor (they are clamped, and the check raises)
$u = new Input('u', DType::Float32, [null, 3]);
$g = (new Graph(['y' => scatter_add($x, $i, $u)]))->withBackend('iree', ['target' => 'cpu']);
foreach ([[0, 1], [5000000, 1]] as $ix) {
    try { echo json_encode(vals($g->compute(['x' => f32(range(1, 6), [2, 3]), 'i' => i64($ix, [2]), 'u' => f32(range(1, 6), [2, 3])])[0])), "\n"; } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
}
// checks => false: no run-time checks (the result is undefined; only that it does not throw is tested elsewhere)
// a graph with an operation the backend cannot do: explicit selection says so
$c = new Input('c', DType::Complex64, [2]);
try { (new Graph(['y' => $c + $c]))->withBackend('iree')->compute(['c' => Buffers\Buffer::fromString(str_repeat("\0", 16))->view(DType::Complex64, [2])]); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); ?>
--EXPECT--
[[4,5,6],[4,5,6],[1,2,3]]
ValueError: take(): an index is out of bounds
[[1,2,3],[9,9,9]]
update_slice(): the region does not fit the tensor
[[2,4,6],[8,10,12]]
scatter_add(): an index is out of range
Backend 'iree' cannot run this graph: dtype Complex64 has no StableHLO type here
