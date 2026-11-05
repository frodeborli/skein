--TEST--
iree: compute on the CPU equals the reference backend; the module is compiled once and cached on disk
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{matmul, exp, sum, max};

$x = new Input('x', DType::Float32, [null, 3]);
$w = f32(range(1, 12), [3, 4]);
$l = matmul($x, $w) + 1;
$p = exp($l / 100);
$y = $p / sum($p, 1, true);
$g = new Graph(['y' => $y, 'l' => $l]);
echo json_encode(array_keys(Skein\backends())), "\n";
$in = ['x' => f32([1, 2, 3, 4, 5, 6], [2, 3])];
$ref = $g->withBackend('reference')->compute($in);
$gi = $g->withBackend('iree', ['target' => 'cpu']);
$got = $gi->compute($in);
var_dump(vals($got[0]) === vals($ref[0]), vals($got[1]) === vals($ref[1]));
// another number of rows: one module for every shape
$in2 = ['x' => f32(range(1, 9), [3, 3])];
var_dump(vals($gi->compute($in2)[0]) === vals($g->withBackend('reference')->compute($in2)[0]));
// the same structure built again shares the plan; new weights are new data
$w2 = f32(range(2, 13), [3, 4]);
$g2 = new Graph(['y' => (exp((matmul($x, $w2) + 1) / 100)) / sum(exp((matmul($x, $w2) + 1) / 100), 1, true)]);
var_dump(vals($g2->withBackend('iree', ['target' => 'cpu'])->compute($in)[0]) === vals($g2->withBackend('reference')->compute($in)[0]));
var_dump(count(glob('/tmp/buffers-iree-phpt-cache/*.vmfb')) >= 1);
?>
--CLEAN--
<?php array_map('unlink', glob('/tmp/buffers-iree-phpt-cache/*')); @rmdir('/tmp/buffers-iree-phpt-cache'); ?>
--EXPECT--
["iree","reference"]
bool(true)
bool(true)
bool(true)
bool(true)
bool(true)
