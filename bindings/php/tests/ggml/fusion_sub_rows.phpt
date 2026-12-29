--TEST--
ggml-cuda (compiler 4): a residual add and the layer norm that reads it, over [rows, 64, 512] (a board's 64 squares, as the chess step's),
form one generated kernel whose row is the norm's: rows * 64 sub-rows of 512, a warp each and four a group, its sums by exchanging
registers with no group memory and no barrier, with the reference's values. Its row was the board's: 64 or 256 groups of 256 threads,
the 64 norms of a row through the group's memory, slower fused than the plugin's layer norm and the add apart
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
SKEIN_KERNEL_NOCACHE=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
if (($argv[1] ?? '') !== 'child') {   // the kernels' sources are written to stderr (SKEIN_KERNEL_DEBUG): read from a child
    $args = explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"));
    $php = [];
    for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
    $out = (string)shell_exec('SKEIN_KERNEL_DEBUG=1 ' . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . ' child 2>&1');
    $srcs = preg_split('/^---- generated kernel \w+$/m', $out);
    array_shift($srcs);
    echo str_contains($out, 'the reference\'s values') ? "the reference's values\n" : $out;
    echo count($srcs) === 1 ? "one generated kernel\n" : count($srcs) . " generated kernels\n";
    $k = $srcs[0] ?? '';
    echo preg_match('/numthreads\(128, 1, 1\)/', $k) && str_contains($k, 'int row = rq / 64;') && str_contains($k, 'int sub = rq % 64;') ? "rows * 64 sub-rows, four warps a group\n" : "geometry: " . substr($k, 0, 3000) . "\n";
    echo !str_contains($k, 'groupshared') && !str_contains($k, 'GroupMemoryBarrier') ? "no group memory, no barrier\n" : "group memory or barriers\n";
    exit;
}
require __DIR__ . '/../grad.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Add, Cast, Graph, Input, LayerNorm, Project};
mt_srand(3);
$R = 24; $P = 64; $D = 512;
$v = ['x' => (new Cast(gfd_rand([$R, $P, $D], 1.0), DType::Float32))->compute(), 'r' => (new Cast(gfd_rand([$R, $P, $D], 1.0), DType::Float32))->compute(),
      'g' => (new Cast(gfd_rand([$D], 0.5), DType::Float32))->compute(), 'b' => (new Cast(gfd_rand([$D], 0.1), DType::Float32))->compute()];
$x = new Input('x', DType::Float32, ['rows', $P, $D]); $r = new Input('r', DType::Float32, ['rows', $P, $D]);
$g = new Input('g', DType::Float32, [$D]); $b = new Input('b', DType::Float32, [$D]);
$h = new Add($x, $r);
$graph = new Graph(['h' => $h, 'y' => new LayerNorm($h, $g, $b)]);   /* (the sum read on: the residual stream) */
$got = array_map(fn($t) => gfd_flat($t->to(CpuDevice::get())), (new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute($graph, $v));
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($graph, $v));
$d = 0.0; foreach ($want as $k => $w) foreach ($w as $e => $z) $d = max($d, abs($z - $got[$k][$e]));
echo $d <= 1e-4 ? "the reference's values\n" : "values $d off\n";
?>
--EXPECT--
the reference's values
one generated kernel
rows * 64 sub-rows, four warps a group
no group memory, no barrier
