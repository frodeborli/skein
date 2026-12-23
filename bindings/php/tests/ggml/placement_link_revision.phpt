--TEST--
placement: the remembered link of a GPU is kept per direction under the revision of the backend's copy path (compiler round 11; regression: ggml's read to the host became five times faster and the one remembered number, measured with the old copy, made every hand-over look 2.5 times slower until the cache was deleted): a cache directory that remembers the device's speeds and an old link of 0.1 GB/s gives a link measured anew, remembered as link_up_mbps@<revision> and link_down_mbps@<revision>, and a second process reads those and measures nothing
--SKIPIF--
<?php
if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip backend not available');
if (!array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !$d['host_accessible'])) die('skip no GPU with a memory of its own (a link to measure)');
?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project};
if (getenv('SKEIN_TEST_LINK_CHILD')) {   // a process of its own: the link libskein plans with for the target
    $t = getenv('SKEIN_TEST_LINK_CHILD');
    echo json_encode((new Project(backend: 'auto', options: ['devices' => [$t]]))->placement(new Graph(['y' => new Input('x', DType::Float32, [4]) + 1.0]))['speeds'][$t]['link_gbps']);
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$dir = sys_get_temp_dir() . '/skein-link-' . getmypid(); @mkdir($dir);
$target = null;
foreach (Skein\devices() as $d) if ($d['backend'] === 'ggml' && !$d['host_accessible'] && $target === null) $target = 'ggml:' . $d['name'];
$child = fn() => (float)json_decode((string)shell_exec('env SKEIN_PROFILE=none SKEIN_CACHE_DIR=' . escapeshellarg($dir) . ' SKEIN_TEST_LINK_CHILD=' . escapeshellarg($target) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' 2>/dev/null'));
$file = "$dir/placement-learned.json";
$first = $child();                                          // an empty cache: everything measured
$doc = json_decode((string)file_get_contents($file), true);
$up = array_values(array_filter(array_keys($doc), fn($k) => str_contains($k, "|$target|") && preg_match('/\|link_up_mbps@[1-9]\d*p\d+$/', $k)));
$down = array_values(array_filter(array_keys($doc), fn($k) => str_contains($k, "|$target|") && preg_match('/\|link_down_mbps@[1-9]\d*p\d+$/', $k)));
echo 'remembered per direction under a revision: ', count($up) === 1 && count($down) === 1 && $doc[$up[0]] > 100 && $doc[$down[0]] > 100 ? 'yes' : 'NO ' . json_encode(array_keys($doc)), "\n";
// the cache as a build before the revision left it: the speeds, and ONE link number, 0.1 GB/s
$old = $doc; unset($old[$up[0]], $old[$down[0]]);
$old[preg_replace('/link_up_mbps@\d+p\d+$/', 'link_mbps', $up[0])] = 100;
file_put_contents($file, json_encode($old));
$again = $child();
$doc2 = json_decode((string)file_get_contents($file), true);
echo 'an old remembered link is not read: ', $again > 1.0 ? 'measured anew' : "NO, $again GB/s", isset($doc2[$up[0]], $doc2[$down[0]]) ? ', and remembered' : ', NOT remembered', "\n";
// the remembered rates are what a later process plans with (set to 3 and 6 GB/s: their harmonic mean is 4)
$doc2[$up[0]] = 3000; $doc2[$down[0]] = 6000;
file_put_contents($file, json_encode($doc2));
$read = $child();
echo 'the remembered rates are read: ', abs($read - 4.0) < 0.01 ? 'yes' : "NO, $read GB/s", "\n";
array_map('unlink', glob("$dir/*")); @rmdir($dir);
?>
--EXPECT--
remembered per direction under a revision: yes
an old remembered link is not read: measured anew, and remembered
the remembered rates are read: yes
