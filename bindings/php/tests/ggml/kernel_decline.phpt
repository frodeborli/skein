--TEST--
ggml-cuda: SKEIN_KERNEL_DECLINE (compiler round 3, a switch for measuring one kernel inside a graph): a generated kernel it names runs as its operations, as if the backend had declined it; the others run as generated code; the results are the reference backend's either way. "all" declines every kernel, an id that names none declines none
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, MatMul, Mul, Sigmoid, Softmax, Tanh};
$H = 64; $T = 3;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [1, $T, $H]); $r = new Input('r', DType::Float32, [1, $T, $H]);
$w = $T32(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $H * $H - 1)), [$H, $H]);
$u = new MatMul(new Add(new Tanh($x), $r), $w);                                   // one kernel before the product,
$g = new Graph(['y' => new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1)]);   // another after it
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [1, $T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [1, $T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
foreach (['' => 'none declined', 'ffffffff' => 'an id that names none', 'all' => 'all declined'] as $decline => $what) {
    putenv("SKEIN_KERNEL_DECLINE=$decline");
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $out = $host($p->compute($g, $in)[0]);
    $k = 0; foreach ($p->stats($g)['plans'] as $pl) $k = max($k, $pl['backend_info']['gen_kernels'] ?? 0);
    $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]));
    echo "$what: ", $k >= 2 ? 'generated kernels' : ($k === 0 ? 'no generated kernel' : "$k generated kernel"), $m <= 2e-6 ? ', as the reference' : ", $m from the reference", "\n";
}
?>
--EXPECT--
none declined: generated kernels, as the reference
an id that names none: generated kernels, as the reference
all declined: no generated kernel, as the reference
