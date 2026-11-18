--TEST--
bin/skein-profile measures a GPU's host link as libskein's own probe does (within 3x of it; regression: the tool copied Int8, which ggml holds as Int32 converted on the host value by value, and measured the link 20 times too slow)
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

// the tool, in a PHP started as this one (its -n and -d extension=... options)
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));   // (no /proc: macOS; paths without spaces)
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$cmd = escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__DIR__ . '/../../../../bin/skein-profile') . ' --backends=ggml --no-save --json 2>/dev/null';
$tool = json_decode((string)shell_exec($cmd), true)['devices'] ?? [];

$checked = 0; $off = [];
foreach ($tool as $target => $d) {
    if (empty($d['link_gbps'])) continue;   // (the CPU: no link)
    $x = new Input('x', DType::Float32, [4]);
    $own = (new Project(backend: 'auto', options: ['devices' => [$target]]))->placement((new Graph(['y' => $x + 1.0])))['speeds'][$target]['link_gbps'];
    $r = $d['link_gbps'] / $own;
    $checked++;
    if (!($r > 1 / 3 && $r < 3)) $off[] = sprintf('%s: %.3g GB/s, libskein\'s probe %.3g', $target, $d['link_gbps'], $own);
}
echo $checked ? ($off ? implode("\n", $off) : 'every GPU link within 3x of libskein\'s probe') : 'no GPU link measured', "\n";
?>
--EXPECT--
every GPU link within 3x of libskein's probe
