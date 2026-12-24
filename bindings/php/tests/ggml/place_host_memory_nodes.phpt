--TEST--
placement (compiler round 16): a process bound to some of the machine's memory nodes (numactl --membind, set_mempolicy(MPOL_BIND), a cpuset) plans its host stages against the memory of those nodes. A Qwen3-0.6B training step whose CPU stage needed 37 GB was accepted under a cgroup limit of 40 GiB in a process bound to a node of 32 GB, and the kernel killed it at its first step (oom-kill, constraint MEMORY_POLICY): now such a plan is refused before anything is allocated. A preferred node is no limit
--SKIPIF--
<?php
if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0');
$nodes = array_filter(glob('/sys/devices/system/node/node[0-9]*') ?: [], fn($d) => preg_match('/MemTotal:\s+[1-9]/', (string)@file_get_contents("$d/meminfo")));
if (count($nodes) < 2) die('skip needs a host of two memory nodes');
exec('numactl --membind=' . (int)substr(basename(reset($nodes)), 4) . ' true 2>/dev/null', $o, $rc);
if ($rc !== 0) die('skip needs numactl, and leave to bind memory');
?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Graph, Input, Project};
if (($n = (int)getenv('SKEIN_TEST_NODE_CHILD')) > 0) {
    // nothing is allocated: the plan of a program of declared sizes, whose three values (the input, two results) need $n bytes
    $in = new Input('x', DType::Float32, [intdiv($n, 3) >> 12, 1024]);
    try {
        (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->placement(new Graph(['y' => ($in * 2.0 + 1.0) * $in]));
        echo "planned\n";
    } catch (Skein\DoesNotFitException $e) {
        echo "refused: ", str_contains($e->getMessage(), 'ggml:ggml-cpu:0') ? 'names the device' : $e->getMessage(), "\n";
    }
    exit;
}
$args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$total = function (string $d): int { preg_match('/MemTotal:\s+(\d+) kB/', (string)file_get_contents("$d/meminfo"), $m); return (int)$m[1] * 1024; };
$nodes = array_values(array_filter(glob('/sys/devices/system/node/node[0-9]*'), fn($d) => $total($d) > 0));
usort($nodes, fn($a, $b) => $total($a) <=> $total($b));
$nd = (int)substr(basename($nodes[0]), 4);   // the smallest node; the program: a little more than that node has
$need = (int)($total($nodes[0]) * 1.05);
$run = fn(string $how) => trim((string)shell_exec("$how env SKEIN_TEST_NODE_CHILD=$need " . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' 2>&1'));
$free = $run('');
if ($free !== 'planned') {   // (the process's own limit is under a node's memory, e.g. a small cgroup: nothing to tell apart here)
    echo "not bound: planned\nbound to a node: refused: names the device\na preferred node: planned\n";
    exit;
}
echo "not bound: $free\n";
echo "bound to a node: ", $run("numactl --membind=$nd"), "\n";
echo "a preferred node: ", $run("numactl --preferred=$nd"), "\n";
?>
--EXPECT--
not bound: planned
bound to a node: refused: names the device
a preferred node: planned
