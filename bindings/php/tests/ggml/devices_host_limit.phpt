--TEST--
devices() (compiler round 20, issue #24): a device of host memory reports what the process may take. Under a cgroup limit (MemoryMax=5G) ggml-cpu:0 reported the machine's memory, 67 GB total and free, whatever the process held; the placement's own figures (the cgroup's limit, less what is held there) were not what an application saw. (cleanup round 1) The limit has one owner (core/src/memory.cpp): a project's host device (memory()) and a placement's host target (placement()) have it too; they had the machine's memory. SKEIN_TEST_CGROUP: the test hook, a directory of a cgroup's files as the only level
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
if (PHP_OS_FAMILY !== 'Linux') die('skip cgroups'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
$cpu = function () { foreach (Skein\devices() as $d) if ($d['backend'] === 'ggml' && $d['name'] === 'ggml-cpu:0') return $d; };
$dir = __DIR__ . '/devices_host_limit.tmp';
@mkdir($dir);
putenv("SKEIN_TEST_CGROUP=$dir");
foreach ([100, 400] as $cur) {
    file_put_contents("$dir/memory.max", (512 << 20) . "\n");
    file_put_contents("$dir/memory.current", ($cur << 20) . "\n");
    file_put_contents("$dir/memory.stat", sprintf("anon %d\nfile 0\nactive_file 0\ninactive_file 0\nshmem 0\n", $cur << 20));
    $d = $cpu();
    printf("limit 512 MB, %d MB held: memory %d MB, free %d MB\n", $cur, $d['memory_bytes'] >> 20, $d['free_memory'] >> 20);
    $p = new Skein\Project(['ggml:ggml-cpu:0' => []]);
    $x = new Skein\Input('x', Buffers\DType::Float32, [4]);
    $g = new Skein\Graph(['y' => $x * (float)$cur]);   // (a program of its own per row)
    $st = $p->placement($g)['stages'][0] ?? [];
    $p->compute($g, ['x' => Buffers\Buffer::fromString(str_repeat(pack('g', 1.0), 4))->view(Buffers\DType::Float32, [4])]);
    $pd = array_values(array_filter($p->memory()['devices'], fn($e) => $e['target'] === 'ggml:ggml-cpu:0'))[0] ?? [];
    printf("  project's device %d MB, placement's host stage has at most %s\n", ($pd['memory'] ?? 0) >> 20, ($st['available'] ?? PHP_INT_MAX) <= (512 << 20) ? 'the limit' : 'MORE: ' . json_encode($st['available'] ?? null));
}
putenv('SKEIN_TEST_CGROUP');
$d = $cpu();
echo "no hook: free within the memory: ", $d['free_memory'] > 0 && $d['free_memory'] <= $d['memory_bytes'] ? 'yes' : 'NO ' . json_encode($d), "\n";
?>
--CLEAN--
<?php $dir = __DIR__ . '/devices_host_limit.tmp'; array_map('unlink', glob("$dir/*") ?: []); @rmdir($dir); ?>
--EXPECT--
limit 512 MB, 100 MB held: memory 512 MB, free 412 MB
  project's device 512 MB, placement's host stage has at most the limit
limit 512 MB, 400 MB held: memory 512 MB, free 112 MB
  project's device 512 MB, placement's host stage has at most the limit
no hook: free within the memory: yes
