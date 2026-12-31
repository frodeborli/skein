--TEST--
pjrt: the matmul precision is the key matmul_precision as for every backend; the plugin's old key 'precision' is gone and an error names the accepted ones
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$x = new Input('x', DType::Float32, [64, 64]);
$g = new Graph(['y' => new MatMul($x, $x)]);
$in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37), range(1, 4096))))->view(DType::Float32, [64, 64])];
$d = Skein\backends()['pjrt'][0];
foreach (['matmul_precision', 'precision'] as $key) {
    try { (new Project(backend: 'pjrt', options: ['device' => $d, $key => 'highest']))->compute($g, $in); echo "$key: ok\n"; }
    catch (Throwable $e) { $m = $e->getMessage(); echo "$key: ", get_class($e), str_contains($m, "no option '$key'") ? ', names the key' : " ($m)", str_contains($m, 'matmul_precision') ? ', matmul_precision among the accepted' : '', "\n"; }
}
?>
--EXPECT--
matmul_precision: ok
precision: ValueError, names the key, matmul_precision among the accepted
