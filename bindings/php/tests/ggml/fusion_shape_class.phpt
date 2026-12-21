--TEST--
ggml-cuda: fusion's cache (compiler round 4): the kernels a plan kept are the groups tried for the next plan of the same shape class (every input's sizes by powers of two), so a new composition of a batch does not form every group again; the plans of 9, 10 and 16 rows (one class) and of 3 rows (another) have the same kernels and the reference backend's results, and a group declined in a class (measured slower) stays its operations for the class's other sizes, named in each plan
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, MatMul, Mul, Sigmoid, Softmax, Tanh};
$H = 64;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, ['rows', $H]); $r = new Input('r', DType::Float32, ['rows', $H]);
$w = $T32(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $H * $H - 1)), [$H, $H]);
$u = new MatMul(new Add(new Tanh($x), $r), $w);
$g = new Graph(['y' => new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1)]);
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ref = new Project(backend: 'reference');
foreach (['SKEIN_FUSE_MEASURE=0' => 'every group formed', 'SKEIN_TEST_KERNEL_COST=100 1' => 'every group measured slower'] as $env => $what) {
    putenv('SKEIN_FUSE_MEASURE'); putenv('SKEIN_TEST_KERNEL_COST'); putenv($env);
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $line = [];
    foreach ([9, 10, 16, 3, 9] as $n) {
        $in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $n * $H - 1)), [$n, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $n * $H - 1)), [$n, $H])];
        $out = $host($p->compute($g, $in)[0]); $want = $host($ref->compute($g, $in)[0]);
        $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $want[$i]));
        $line[] = "$n rows " . ($m <= 2e-6 ? 'ok' : "$m off");
    }
    $ks = []; $named = [];
    foreach ($p->stats($g)['plans'] as $pl) { $ks[] = $pl['backend_info']['gen_kernels'] ?? 0; $c = 0; foreach ($pl['kernels_declined'] ?? [] as $d) $c += $d[1]; $named[] = $c; }
    echo "$what: ", implode(', ', $line), "; ", count($ks), " plans, kernels ", implode(' ', $ks), ", groups named ", implode(' ', $named), "\n";
}
?>
--EXPECT--
every group formed: 9 rows ok, 10 rows ok, 16 rows ok, 3 rows ok, 9 rows ok; 4 plans, kernels 2 2 2 2, groups named 0 0 0 0
every group measured slower: 9 rows ok, 10 rows ok, 16 rows ok, 3 rows ok, 9 rows ok; 4 plans, kernels 0 0 0 0, groups named 2 2 2 2
