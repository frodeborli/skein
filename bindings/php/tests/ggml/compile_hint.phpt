--TEST--
every compile is a hint (code "compile", SK_HINT_HINT: stderr when it is a terminal): one line a compile, with the graph, the backend and device, the steps, the input shapes, the time, and for a graph compiled before the shape that changed. A graph run at two shapes and the first again compiles twice
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip');
if (!in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
if (getenv('SKEIN_TEST_HINT_CHILD')) {   // a process of its own: its stderr is the hints
    $g = new Graph(['y' => new Input('x', DType::Float32, [null, 4]) + 1.0]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    foreach ([2, 3, 2] as $rows) $p->compute($g, ['x' => Buffer::fromString(pack('f*', ...array_fill(0, $rows * 4, 1.0)))->view(DType::Float32, [$rows, 4])]);
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$cmd = 'env SKEIN_PROFILE=none SKEIN_TEST_HINT_CHILD=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__);
$out = (string)shell_exec('script -qec ' . escapeshellarg($cmd) . ' /dev/null');   // a terminal for the child: its stderr is a pty (the hints), its stdout too (nothing)
$lines = array_values(array_filter(explode("\n", $out), fn($l) => str_contains($l, 'compile:')));
$lines = array_map('rtrim', $lines);   // (a pty's line ends are CR LF)
echo 'compiles: ', count($lines), "\n";
foreach ($lines as $i => $l) echo $i, ': ', preg_replace('/, [0-9]+\.[0-9]+ s/', ', T s', $l), "\n";
?>
--EXPECTF--
compiles: 2
0: skein: compile: graph on ggml:ggml-cpu:0, %d steps, inputs x[2,4], T s
1: skein: compile: graph on ggml:ggml-cpu:0, %d steps, inputs x[3,4], T s, shape changed: x[2,4] -> x[3,4]
