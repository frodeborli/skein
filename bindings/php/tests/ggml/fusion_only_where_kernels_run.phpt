--TEST--
Fusion groups are formed only where a generated kernel can run (compiler round 3): the reference backend and ggml-cpu (no generated kernels there) get the graph's operations as they are, without the groups being formed and decomposed again (SKEIN_FUSE_DEBUG prints each group formed: none there); ggml-cuda forms them. The results are the reference backend's either way
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = $h = false; foreach (Skein\backends()['ggml'] as $d) { if (str_starts_with($d, 'ggml-cuda')) $c = true; if (str_starts_with($d, 'ggml-cpu')) $h = true; } if (!$c || !$h) die('skip needs ggml-cuda and ggml-cpu'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_FUSE_DEBUG=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, Sigmoid, Softmax, Tanh};
$H = 64; $T = 3;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [1, 'seq', $H]); $r = new Input('r', DType::Float32, [1, 'seq', $H]);
$u = new Add(new Tanh($x), $r);
$g = new Graph(['y' => new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1)]);
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [1, $T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [1, $T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = $cpu = ''; foreach (Skein\backends()['ggml'] as $d) { if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d; if (!$cpu && str_starts_with($d, 'ggml-cpu')) $cpu = $d; }
$bad = [];
fprintf(STDERR, "reference\n");
$ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
foreach (['ggml-cpu' => $cpu, 'ggml-cuda' => $cuda] as $name => $d) {
    fprintf(STDERR, "$name\n");
    $out = $host((new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in)[0]);
    $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]));
    if ($m > 2e-6) $bad[] = "$name: $m from the reference";
}
fprintf(STDERR, "%s\n", $bad ? implode("\n", $bad) : 'as the reference');
?>
--EXPECTREGEX--
^reference
ggml-cpu
ggml-cuda
(fusion: [^\n]*\n)+as the reference$
