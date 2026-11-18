--TEST--
bin/skein-profile measures a pjrt GPU with its inputs in the device's memory (regression, round 46: they stayed on the host, every timed run uploaded them, and the memory read 0.7 GB/s): a host link is measured, and the device's memory is faster than it
--SKIPIF--
<?php if (!extension_loaded('skein') || !array_filter(Skein\backends()['pjrt'] ?? [], fn($d) => str_contains($d, 'cuda'))) die('skip no pjrt CUDA device'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// the tool, in a PHP started as this one (its -n and -d extension=... options)
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (no /proc: macOS; paths without spaces)
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$cmd = escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__DIR__ . '/../../../../bin/skein-profile') . ' --backends=pjrt --no-save --json 2>/dev/null';
$tool = json_decode((string)shell_exec($cmd), true)['devices'] ?? [];
foreach ($tool as $target => $d) {
    if (!str_contains($target, 'cuda')) continue;
    echo $target, ': ', !empty($d['link_gbps']) && ($d['bw_gbps'] ?? 0) > $d['link_gbps'] ? 'a link measured, the memory faster than it' : sprintf('memory %.3g GB/s, link %.3g GB/s', $d['bw_gbps'] ?? 0, $d['link_gbps'] ?? 0), "\n";
}
?>
--EXPECT--
pjrt:pjrt-cuda:0: a link measured, the memory faster than it
