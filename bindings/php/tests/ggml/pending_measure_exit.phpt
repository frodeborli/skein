--TEST--
ggml: a measurement queued for the compile thread (an attention planned while another run was live) holds its context: the process ending while it is measured is a clean exit (PHP's module shutdown released the context first, the measurement then retained it: heap-use-after-free under ASan, "corrupted double-linked list" in named_ops' run)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Attention, Graph, Input, MatMul, Project};
use function Skein\setup_async;
if (($argv[1] ?? '') === 'child') {
    $f32 = fn(array $sh, float $z) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37 + $z), range(0, array_product($sh) - 1))))->view(DType::Float32, $sh);
    $n = 2048;
    $x = new Input('x', DType::Float32, [$n, $n]);
    $y = $x; for ($i = 0; $i < 24; $i++) $y = new MatMul($y, $x);
    $long = new Graph(['y' => $y]);
    [$hq, $hk, $d, $t] = [4, 2, 96, 37];
    $att = new Graph(['o' => new Attention(new Input('q', DType::Float32, [1, $hq, $t, $d]), new Input('k', DType::Float32, [1, $hk, $t, $d]), new Input('v', DType::Float32, [1, $hk, $t, $d]), causal: true)]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'async_min_ns' => 0]);
    $p->compute($long, ['x' => $f32([$n, $n], 0.0)]);   // (planned and run once before: the next run is only a run)
    setup_async(fn($s) => Fiber::suspend($s));
    $a = new Fiber(fn() => $p->compute($long, ['x' => $f32([$n, $n], 1.0)]));
    $s = $a->start();   // the long run under way (suspended: live)
    $p->compute($att, ['q' => $f32([1, $hq, $t, $d], 1.0), 'k' => $f32([1, $hk, $t, $d], 2.0), 'v' => $f32([1, $hk, $t, $d], 3.0)]);   // (on this thread, while it is)
    while (!$a->isTerminated()) { if (is_resource($s)) { $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 10); } $s = $a->resume(); }
    usleep((int)($argv[2]));   // (the compile thread begins the measurement once no run is live)
    echo "done\n";
    exit;
}
$args = is_readable('/proc/self/cmdline') ? explode("\0", rtrim((string)file_get_contents('/proc/self/cmdline'), "\0"))
    : preg_split('/\s+/', trim((string)shell_exec('ps -o args= -p ' . getmypid())));
$php = [];
for ($i = 1; $i < count($args) && !str_ends_with($args[$i], '.php'); $i++) if ($args[$i] !== '-f') $php[] = escapeshellarg($args[$i]);
$tmp = sys_get_temp_dir() . '/skein-pend-exit-' . getmypid();
foreach ([0, 100000, 300000] as $pause) {   // (the process ends before the measurement, while it is under way, after)
    exec('rm -rf ' . escapeshellarg($tmp));
    @mkdir($tmp, 0777, true);
    $out = []; $rc = 0;
    exec('env -u SKEIN_KERNEL_NOCACHE -u SKEIN_TEST_ATTENTION_COST -u SKEIN_ATTENTION_MEASURE SKEIN_PROFILE=none SKEIN_TIMING=1 SKEIN_CACHE_DIR=' . escapeshellarg($tmp) . ' '
        . escapeshellarg(PHP_BINARY) . ' ' . implode(' ', $php) . ' ' . escapeshellarg(__FILE__) . " child $pause 2>&1", $out, $rc);
    $text = implode("\n", $out);
    $queued = str_contains($text, 'attention on ggml-cuda:0 not timed while other runs run');
    echo "pause $pause us: ", $rc === 0 && in_array('done', $out, true) && $queued ? 'queued, a clean exit' : "exit $rc, queued " . json_encode($queued) . ': ' . substr($text, -400), "\n";
}
exec('rm -rf ' . escapeshellarg($tmp));
?>
--EXPECT--
pause 0 us: queued, a clean exit
pause 100000 us: queued, a clean exit
pause 300000 us: queued, a clean exit
