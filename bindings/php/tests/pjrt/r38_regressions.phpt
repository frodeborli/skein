--TEST--
pjrt: tensors with a zero-length dimension and slices with a negative step other than -1 run (both were refused for IREE's sake, which the shared StableHLO translation no longer serves): equal to the reference backend, forward and gradient
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['pjrt'])) die('skip the pjrt plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{Concat, Mul, Neg, Slice, Sum};

$v = []; for ($i = 0; $i < 7 * 3; $i++) $v[] = $i * 0.25 - 2;
$x = Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [7, 3]);
$e = Buffer::fromString('')->view(DType::Float32, [0, 3]);
$X = new Input('x', DType::Float32, [7, 3]);
$E = new Input('e', DType::Float32, [0, 3]);
$s = new Slice($X, [[null, null, -3], [2, 0, -2]]);
$g = new Graph([$s, new Neg($E), new Sum($E, 0), new Concat([$E, new Slice($X, [[0, 2]])], 0), ...Skein\grad(new Sum(new Mul($s, $s)), [$X])]);
$flat = fn($t) => array_product($t->shape->toArray()) ? array_values(unpack('g*', $t->to(Buffers\CpuDevice::get())->convert(DType::Float32)->buffer->toString())) : [];
$want = array_map($flat, (new Skein\Project(backend: 'reference'))->compute($g, ['x' => $x, 'e' => $e]));
$pg = new Skein\Project(backend: 'pjrt');
$got = array_map($flat, $pg->compute($g, ['x' => $x, 'e' => $e]));
foreach ($want as $k => $w) printf("result %d: %s\n", $k, $got[$k] === $w ? 'as the reference' : 'differs ' . json_encode($got[$k]));
echo 'ran on: ', implode(', ', array_unique(array_map(fn($p) => (string)$p['backend'], $pg->stats($g)['plans']))), "\n";
?>
--EXPECTF--
result 0: as the reference
result 1: as the reference
result 2: as the reference
result 3: as the reference
result 4: as the reference
ran on: pjrt%A
