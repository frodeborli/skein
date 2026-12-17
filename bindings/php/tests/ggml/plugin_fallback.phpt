--TEST--
plugin fallback (issue #15): the ggml plugin of a build with CUDA does not load on a machine without the NVIDIA driver (libcuda.so.1 missing: libggml needs libggml-cuda needs libcuda); libskein then loads libskein-fallback-ggml.so beside it, the plugin built against a CPU-only ggml, and the ggml-cpu device works. Simulated by a libcuda.so.1 that is not a library, first on the child's library path (nothing is uninstalled)
--SKIPIF--
<?php
$p = getenv('SKEIN_PLUGIN_PATH') ?: '';
if (!str_ends_with($p, '/libskein-backend-ggml.so') || !is_file(dirname($p) . '/libskein-fallback-ggml.so')) echo 'skip needs a build with SKEIN_GGML_FALLBACK_LIB_DIR';
if (!is_file('/proc/self/cmdline')) echo 'skip needs /proc';
?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
if (getenv('FALLBACK_CHILD')) {
    $devs = Skein\backends()['ggml'] ?? [];
    echo "devices: ", implode(',', array_filter($devs, fn($d) => !str_starts_with($d, 'ggml-cpu')) ) ?: 'only the CPU', "\n";
    echo "cpu: ", in_array('ggml-cpu:0', $devs) ? 'yes' : 'no', "\n";
    exit;
}
$dir = sys_get_temp_dir() . '/skein-nolibcuda-' . getmypid();
mkdir($dir);
file_put_contents("$dir/libcuda.so.1", '');
$cmd = array_map('strval', explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0")));
$env = getenv() + [];
$env['FALLBACK_CHILD'] = '1';
$env['LD_LIBRARY_PATH'] = $dir . (isset($env['LD_LIBRARY_PATH']) && $env['LD_LIBRARY_PATH'] !== '' ? ':' . $env['LD_LIBRARY_PATH'] : '');
$pr = proc_open($cmd, [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, $env);
$out = stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
proc_close($pr);
unlink("$dir/libcuda.so.1");
rmdir($dir);
echo $out;
echo "no warning about the plugin: ", str_contains($out . $err, 'does not load') ? 'no' : 'yes', "\n";
?>
--EXPECT--
devices: only the CPU
cpu: yes
no warning about the plugin: yes
