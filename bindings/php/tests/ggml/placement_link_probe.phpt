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
if (getenv('SKEIN_TEST_LINK_CHILD')) {
    // a process of its own: first the link libskein measures for the target (a cold process, into the empty cache directory), then what
    // a large hand-over runs at in this same process: 256 MB each way, the fastest of five (as the probe takes its least time)
    $t = getenv('SKEIN_TEST_LINK_CHILD');
    (new Project(backend: 'auto', options: ['devices' => [$t]]))->placement(new Graph(['y' => new Input('x', DType::Float32, [4]) + 1.0]));
    $n = 64 << 20;
    $dev = new Skein\ggml\Device(substr($t, 5));
    $h = Buffer::fromString(str_repeat(pack('g', 1.5), $n))->view(DType::Float32, [$n]);
    $x = $h->to($dev); $b = $x->to(CpuDevice::get()); unset($b);
    $up = $down = [];
    for ($i = 0; $i < 5; $i++) {
        $t0 = hrtime(true); $y = $h->to($dev); $up[] = (hrtime(true) - $t0) / 1e9; unset($y);
        $t0 = hrtime(true); $b = $x->to(CpuDevice::get()); $down[] = (hrtime(true) - $t0) / 1e9; unset($b);
    }
    printf("real %.0f %.0f\n", 4 * $n / min($up) / 1e6, 4 * $n / min($down) / 1e6);
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
// (compiler round 15) The probe and the copies it is compared with run in ONE process held on ONE memory node. They were two processes
// wherever the scheduler put each, and on a host of two nodes the card's link is not one rate: an RTX 3090 on node 0 reads to the host at
// 6.7 GB/s from node 0's processors and memory and at 2.4 from node 1's (3.5 with the two mixed; to the card 7.4 or 3.7). So the test
// compared a probe on one node with copies on the other and failed a gate ("PROBED 6964 MB/s, 256 MB runs 3579") with nothing wrong
$pin = '';
$nodes = glob('/sys/devices/system/node/node[0-9]*');
if (count($nodes) > 1) {
    $nd = (int)substr(basename($nodes[0]), 4);
    $cpus = trim((string)@file_get_contents("$nodes[0]/cpulist"));
    foreach (["numactl --cpunodebind=$nd --membind=$nd", "taskset -c $cpus"] as $c) { exec("$c true 2>/dev/null", $o, $rc); if ($rc === 0) { $pin = $c; break; } }
}
foreach (Skein\devices() as $d) {
    if ($d['backend'] !== 'ggml' || $d['host_accessible'] || $d['memory_bytes'] < (4 << 30)) continue;
    $target = 'ggml:' . $d['name'];
    // up to three times, each a new process and an empty cache: the first whose two rates agree ends it. Both sides are clocks on a host
    // that does other things, and a moment's load slows one of them; a probe of the wrong kind is wrong every time (the 32 MB mean was
    // 38% under card -> host on CUDA and 41% on Vulkan)
    $tries = [];
    for ($try = 0; $try < 3; $try++) {
        $dir = sys_get_temp_dir() . '/skein-linkp-' . getmypid(); @mkdir($dir);
        $o = (string)shell_exec("$pin env SKEIN_PROFILE=none SKEIN_CACHE_DIR=" . escapeshellarg($dir) . ' SKEIN_TEST_LINK_CHILD=' . escapeshellarg($target) . ' ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' 2>/dev/null');
        $doc = json_decode((string)@file_get_contents("$dir/placement-learned.json"), true) ?: [];
        array_map('unlink', glob("$dir/*")); @rmdir($dir);
        $real = preg_match('/^real (\d+) (\d+)$/m', $o, $m) ? ['up' => (float)$m[1], 'down' => (float)$m[2]] : ['up' => 0, 'down' => 0];
        $out = '';
        $ok = true;
        foreach (['up' => 'host -> card', 'down' => 'card -> host'] as $w => $name) {
            $k = array_values(array_filter(array_keys($doc), fn($k) => str_contains($k, "|$target|") && preg_match("/\\|link_{$w}_mbps@/", $k)));
            $got = count($k) === 1 ? $doc[$k[0]] : 0;
            $in = $real[$w] > 0 && $got >= 0.7 * $real[$w] && $got <= 1.3 * $real[$w];   // (within 30% either way)
            $ok = $ok && $in;
            $out .= "$name: " . ($in ? 'the probed rate is what 256 MB runs at' : sprintf('PROBED %.0f MB/s, 256 MB runs %.0f MB/s', $got, $real[$w])) . "\n";
        }
        $tries[] = $out;
        if ($ok) break;
    }
    $blocks[$ok ? $out : implode("and again:\n", $tries)][] = $target;
}
foreach ($blocks as $out => $devs) echo count($blocks) > 1 ? implode(', ', $devs) . ":\n" : '', $out;
?>
--EXPECT--
host -> card: the probed rate is what 256 MB runs at
card -> host: the probed rate is what 256 MB runs at
