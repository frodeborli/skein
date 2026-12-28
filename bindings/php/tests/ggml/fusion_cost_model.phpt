--TEST--
ggml-cuda: fusion's cost model (compiler round 4): a fusion group is a generated kernel unless the kernel is measured slower than its operations on the device by more than the measurement's margin (compiler 4: within it the kernel is formed, where the operations stayed before). A group measured slower runs as its operations (the plan says which and why: stats "kernels_declined"), one measured faster as generated code; the results are the reference backend's either way. The measurement is kept beside the compiled kernels (<cache>/kernels/<hash>.cost); SKEIN_FUSE_MEASURE=0 forms every group unmeasured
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
$dir = sys_get_temp_dir() . '/skein-cost-' . getmypid(); @mkdir($dir); putenv("SKEIN_CACHE_DIR=$dir");
$H = 64; $T = 3;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [1, $T, $H]); $r = new Input('r', DType::Float32, [1, $T, $H]);
$w = $T32(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $H * $H - 1)), [$H, $H]);
$u = new MatMul(new Add(new Tanh($x), $r), $w);                                   // one group before the product,
$g = new Graph(['y' => new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1)]);   // another after it
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [1, $T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [1, $T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
$run = function (string $what) use ($g, $in, $host, $cuda, $ref) {
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $out = $host($p->compute($g, $in)[0]);
    $k = 0; $why = [];
    foreach ($p->stats($g)['plans'] as $pl) { $k = max($k, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['kernels_declined'] ?? [] as $d) $why[] = $d; }
    $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]));
    echo "$what: ", $k >= 2 ? 'generated kernels' : ($k === 0 ? 'no generated kernel' : "$k generated kernel"), $m <= 2e-6 ? ', as the reference' : ", $m from the reference", "\n";
    return [$k, $why];
};
putenv('SKEIN_TEST_KERNEL_COST=100 1');
[, $why] = $run('measured slower');
$n = 0; foreach ($why as $d) $n += $d[1];
echo "  the plan names $n groups: ", preg_match('/^generated kernel [0-9a-f]{8} \(.*fused from.*\) on ggml: measured slower than its operations on ggml-cuda:\d+ at \d+ rows: 100\.0 us against 1\.0 us$/', $why[0][0] ?? '') ? 'measured slower than its operations, with both times' : json_encode($why), "\n";
putenv('SKEIN_TEST_KERNEL_COST=1 100');
[, $why] = $run('measured faster');
echo "  the plan names ", count($why), " groups\n";
putenv('SKEIN_TEST_KERNEL_COST=99 100');
$run('within the measurement\'s margin');
putenv('SKEIN_TEST_KERNEL_COST');
putenv('SKEIN_FUSE_MEASURE=0');
$run('not measured (SKEIN_FUSE_MEASURE=0)');
echo "  cost files: ", count(glob("$dir/kernels/*.cost")), "\n";
putenv('SKEIN_FUSE_MEASURE');
(function () use ($g, $in, $host, $cuda, $ref) {   // measured for real: either answer, the reference's results, and the measurement kept
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $out = $host($p->compute($g, $in)[0]);
    $k = 0; $n = 0;
    foreach ($p->stats($g)['plans'] as $pl) { $k = max($k, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['kernels_declined'] ?? [] as $d) $n += $d[1]; }
    $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]));
    echo "measured on the device: ", $k + $n === 2 ? 'each group a kernel or named with its times' : "$k kernels, $n named", $m <= 2e-6 ? ', as the reference' : ", $m from the reference", "\n";
    return [$k, $n];
})();
$files = glob("$dir/kernels/*.cost"); $ok = count($files) === 2;
foreach ($files as $f) { $v = sscanf(file_get_contents($f), '%f %f'); $ok = $ok && $v[0] > 0 && $v[1] > 0; }
echo "  cost files: ", $ok ? 'one a group, two times each' : json_encode(array_map('file_get_contents', $files)), "\n";
exec('rm -rf ' . escapeshellarg($dir));
?>
--EXPECT--
measured slower: no generated kernel, as the reference
  the plan names 2 groups: measured slower than its operations, with both times
measured faster: generated kernels, as the reference
  the plan names 0 groups
within the measurement's margin: generated kernels, as the reference
not measured (SKEIN_FUSE_MEASURE=0): generated kernels, as the reference
  cost files: 0
measured on the device: each group a kernel or named with its times, as the reference
  cost files: one a group, two times each
