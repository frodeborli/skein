--TEST--
placement (widen round 11): what the process may still take in host memory does not change a placement that fits: for one program, devices
and caps the stages are the same whatever is left (SKEIN_TEST_HOST_LEFT from 256 MB to 32 GB). Round 10 limited a host target by the
system's MemAvailable and the cgroup's memory.current (page cache and the allocator's free memory included): skein-std's ProjectTest
'step 8' rows were refused inside the whole suite ("ggml-cpu 1.63 GB") and passed alone. And a cgroup whose memory is mostly page cache (the
model files read; the kernel reclaims it at the limit) leaves the process that memory (SKEIN_TEST_CGROUP: a cgroup's files, the test hook)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$N = 1024;
$x = Buffer::fromString(str_repeat(pack('g', 0.5), $N * $N))->view(DType::Float32, [$N, $N]);
$in = new Input('x', DType::Float32, [$N, $N]);
$h = $in;
for ($i = 0; $i < 6; $i++) $h = new MatMul($h, $in) * 0.001;
$G = fn(float $k = 1.0) => new Graph(['y' => $h * $k]);   // (a program of its own per run: a placement that ran is kept for its program)
$devs = array_values(array_filter(['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0'], fn($d) => in_array(substr($d, 5), Skein\backends()['ggml'], true)));
$seen = [];
foreach ([256 << 20, 1 << 30, 4 << 30, 32 << 30] as $left) {
    putenv("SKEIN_TEST_HOST_LEFT=$left");
    $p = (new Project(backend: 'auto', options: ['devices' => $devs]))->placement($G(), ['x' => $x]);
    $seen[implode(' > ', array_map(fn($s) => $s['device'] . ':' . array_sum($s['op_counts']), $p['stages']))] = true;
}
putenv('SKEIN_TEST_HOST_LEFT');
$dir = sys_get_temp_dir() . '/skein-cgroup-' . getmypid();
@mkdir($dir);
file_put_contents("$dir/memory.max", (512 << 20) . "\n");
putenv("SKEIN_TEST_CGROUP=$dir");
file_put_contents("$dir/memory.stat", "anon 536870912\nfile 0\nactive_file 0\ninactive_file 0\nshmem 0\n");   // all of it held
file_put_contents("$dir/memory.current", (512 << 20) . "\n");
try {
    (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($G(2.0), ['x' => $x]);
    echo "held: ran\n";
} catch (Skein\DoesNotFitException $e) { echo "held: refused\n"; }
file_put_contents("$dir/memory.current", (500 << 20) . "\n");   // 500 MB charged, 480 MB of it page cache
file_put_contents("$dir/memory.stat", "anon 20971520\nfile 503316480\nactive_file 251658240\ninactive_file 251658240\nshmem 0\n");
try {
    (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($G(3.0), ['x' => $x]);
    echo "page cache: ran\n";
} catch (Skein\DoesNotFitException $e) { echo "page cache: refused\n"; }
putenv('SKEIN_TEST_CGROUP');
array_map('unlink', glob("$dir/*")); rmdir($dir);
echo count($seen) === 1 ? "one placement for every amount left\n" : "placements differ: " . implode(' | ', array_keys($seen)) . "\n";
?>
--EXPECT--
held: refused
page cache: ran
one placement for every amount left
