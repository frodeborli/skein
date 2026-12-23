--TEST--
placement: the link a GPU is probed with is the rate large hand-overs run at (compiler round 13): the marginal rate between a 32 MB and a 160 MB copy. Three 32 MB copies measured card -> host at 3.9 GB/s where 256 MB runs 6.3 (a tensor of under 64 MiB is read as one piece), so a 512 MB hand-over was planned 29 ms slow of its 78
--SKIPIF--
<?php
if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip backend not available');
if (getenv('SKEIN_PHPT_PARALLEL')) die('skip a timing test: run alone');
if (!array_filter(Skein\devices(), fn($d) => $d['backend'] === 'ggml' && !$d['host_accessible'] && $d['memory_bytes'] >= (4 << 30))) die('skip no GPU with 4 GB of its own (a link to measure)');
?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project};
if (getenv('SKEIN_TEST_LINK_CHILD')) {   // a process of its own: the link libskein measures for the target, into the cache directory
    $t = getenv('SKEIN_TEST_LINK_CHILD');
    (new Project(backend: 'auto', options: ['devices' => [$t]]))->placement(new Graph(['y' => new Input('x', DType::Float32, [4]) + 1.0]));
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
foreach (Skein\devices() as $d) {
    if ($d['backend'] !== 'ggml' || $d['host_accessible'] || $d['memory_bytes'] < (4 << 30)) continue;
    $target = 'ggml:' . $d['name'];
    // what a large hand-over runs at here: 256 MB each way, the fastest of five (as the probe takes its least time: the median of five read
    // 3.6 GB/s once in a gate, compiler round 14, where every other run reads 6.3; a busy host at that moment, not the link)
    $n = 64 << 20;
    $dev = new Skein\ggml\Device($d['name']);
    $h = Buffer::fromString(str_repeat(pack('g', 1.5), $n))->view(DType::Float32, [$n]);
    $x = $h->to($dev); $b = $x->to(CpuDevice::get()); unset($b);
    $up = $down = [];
    for ($i = 0; $i < 5; $i++) {
        $t0 = hrtime(true); $y = $h->to($dev); $up[] = (hrtime(true) - $t0) / 1e9; unset($y);
        $t0 = hrtime(true); $b = $x->to(CpuDevice::get()); $down[] = (hrtime(true) - $t0) / 1e9; unset($b);
    }
    unset($x, $h);
    sort($up); sort($down);
    $real = ['up' => 4 * $n / $up[0] / 1e6, 'down' => 4 * $n / $down[0] / 1e6];
    // what the planner measures and remembers, an empty cache
    $dir = sys_get_temp_dir() . '/skein-linkp-' . getmypid(); @mkdir($dir);
    shell_exec('env SKEIN_PROFILE=none SKEIN_CACHE_DIR=' . escapeshellarg($dir) . ' SKEIN_TEST_LINK_CHILD=' . escapeshellarg($target) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' 2>/dev/null');
    $doc = json_decode((string)@file_get_contents("$dir/placement-learned.json"), true) ?: [];
    array_map('unlink', glob("$dir/*")); @rmdir($dir);
    $out = '';
    foreach (['up' => 'host -> card', 'down' => 'card -> host'] as $w => $name) {
        $k = array_values(array_filter(array_keys($doc), fn($k) => str_contains($k, "|$target|") && preg_match("/\\|link_{$w}_mbps@/", $k)));
        $got = count($k) === 1 ? $doc[$k[0]] : 0;
        // (within 30% either way: the 32 MB mean was 38% under card -> host on CUDA and 41% on Vulkan)
        $out .= "$name: " . ($got >= 0.7 * $real[$w] && $got <= 1.3 * $real[$w] ? 'the probed rate is what 256 MB runs at' : sprintf('PROBED %.0f MB/s, 256 MB runs %.0f MB/s', $got, $real[$w])) . "\n";
    }
    $blocks[$out][] = $target;
}
foreach ($blocks as $out => $devs) echo count($blocks) > 1 ? implode(', ', $devs) . ":\n" : '', $out;
?>
--EXPECT--
host -> card: the probed rate is what 256 MB runs at
card -> host: the probed rate is what 256 MB runs at
