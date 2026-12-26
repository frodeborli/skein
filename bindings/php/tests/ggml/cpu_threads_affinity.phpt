--TEST--
ggml-cpu (cleanup round 1): the threads of a run are the cores the process may run on, not half the machine's hardware threads whatever its affinity. Before, a process bound to two processors (taskset, numactl, a container's cpuset) ran 28 threads on a 56-thread machine: they wait for each other at every operation, and a tiny model's pass took 1.1 s instead of 1-2 ms under numactl
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (PHP_OS_FAMILY !== 'Linux' || !is_dir('/proc/self/task')) die('skip needs Linux /proc');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0');
if (trim((string)shell_exec('command -v taskset')) === '') die('skip needs taskset'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Project};
if (getenv('SKEIN_TEST_THREADS_CHILD')) {   // a process of its own: the threads one run on ggml-cpu adds
    $before = count(glob('/proc/self/task/*'));
    $x = new Input('x', DType::Float32, [256, 256]);
    $v = Buffer::fromString(str_repeat(pack('g', 0.5), 256 * 256))->view(DType::Float32, [256, 256]);
    (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute(new Graph(['y' => new MatMul($x, $x)]), ['x' => $v]);
    echo count(glob('/proc/self/task/*')) - $before;
    exit;
}
// two of the processors this process may run on
preg_match('/^Cpus_allowed_list:\s*(\S+)/m', (string)file_get_contents('/proc/self/status'), $m);
$cpus = [];
foreach (explode(',', $m[1] ?? '') as $r) { [$a, $b] = array_map('intval', explode('-', $r) + [1 => $r]); for ($c = $a; $c <= $b && count($cpus) < 2; $c++) $cpus[] = $c; }
$args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$added = trim((string)shell_exec('env SKEIN_PROFILE=none CUDA_VISIBLE_DEVICES= GGML_VK_VISIBLE_DEVICES= SKEIN_TEST_THREADS_CHILD=1 taskset -c ' . implode(',', $cpus) . ' '
    . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' 2>/dev/null'));
echo 'the threads a run adds on ', count($cpus), ' processors: ', preg_match("/^\d+$/", $added) && (int)$added <= count($cpus) ? 'at most ' . count($cpus) : "MORE: $added", "\n";
?>
--EXPECT--
the threads a run adds on 2 processors: at most 2
