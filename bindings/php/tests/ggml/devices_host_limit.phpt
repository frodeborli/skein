--TEST--
devices() (compiler round 20, issue #24): a device of host memory reports what the process may take. Under a cgroup limit (MemoryMax=5G) ggml-cpu:0 reported the machine's memory, 67 GB total and free, whatever the process held; the placement's own figures (the cgroup's limit, less what is held there) were not what an application saw. SKEIN_TEST_CGROUP: the test hook, a directory of a cgroup's files as the only level
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
if (PHP_OS_FAMILY !== 'Linux') die('skip cgroups'); ?>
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
}
putenv('SKEIN_TEST_CGROUP');
$d = $cpu();
echo "no hook: free within the memory: ", $d['free_memory'] > 0 && $d['free_memory'] <= $d['memory_bytes'] ? 'yes' : 'NO ' . json_encode($d), "\n";
?>
--CLEAN--
<?php $dir = __DIR__ . '/devices_host_limit.tmp'; array_map('unlink', glob("$dir/*") ?: []); @rmdir($dir); ?>
--EXPECT--
limit 512 MB, 100 MB held: memory 512 MB, free 412 MB
limit 512 MB, 400 MB held: memory 512 MB, free 112 MB
no hook: free within the memory: yes
