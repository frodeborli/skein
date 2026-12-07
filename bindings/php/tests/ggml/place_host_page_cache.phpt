--TEST--
placement (widen round 11, Linux): under a cgroup limit, the page cache charged to the cgroup (the model files read: the kernel reclaims it at
the limit) is not memory the process holds. A cgroup of 512 MB whose 500 MB charged are 480 MB of page cache leaves a host target room for a
small program; the same 500 MB held as anonymous memory, and then all 512 MB, refuse it (DoesNotFitException). SKEIN_TEST_CGROUP: the test
hook, a directory of a cgroup's files (memory.max, memory.current, memory.stat) as the only level
--SKIPIF--
<?php if (PHP_OS_FAMILY !== 'Linux') die('skip cgroups are Linux\'s');
if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
$N = 1024;
$x = Buffer::fromString(str_repeat(pack('g', 0.5), $N * $N))->view(DType::Float32, [$N, $N]);
$in = new Input('x', DType::Float32, [$N, $N]);
$G = function (int $n) use ($in) { $h = $in; for ($i = 0; $i < $n; $i++) $h = new MatMul($h, $in) * 0.001; return new Graph(['y' => $h]); };   // (a program of its own per run: a placement that ran is kept for its program)
$dir = sys_get_temp_dir() . '/skein-cgroup-' . getmypid();
@mkdir($dir);
putenv("SKEIN_TEST_CGROUP=$dir");
$n = 5;
foreach (['mostly page cache' => [500, 480], 'held' => [500, 0], 'full' => [512, 0]] as $name => [$cur, $cache]) {
    file_put_contents("$dir/memory.max", (512 << 20) . "\n");
    file_put_contents("$dir/memory.current", ($cur << 20) . "\n");
    file_put_contents("$dir/memory.stat", sprintf("anon %d\nfile %d\nactive_file %d\ninactive_file %d\nshmem 0\n", ($cur - $cache) << 20, $cache << 20, ($cache >> 1) << 20, ($cache - ($cache >> 1)) << 20));
    try {
        (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($G(++$n), ['x' => $x]);
        echo "$name: ran\n";
    } catch (Skein\DoesNotFitException $e) { echo "$name: refused\n"; }
}
putenv('SKEIN_TEST_CGROUP');
array_map('unlink', glob("$dir/*")); rmdir($dir);
?>
--EXPECT--
mostly page cache: ran
held: refused
full: refused
