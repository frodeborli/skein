--TEST--
ggml-cuda: (ternary round 12, issue #7) a coalesced pass whose operations' temporaries the device has not the memory for is refused before it runs, and its calls run as smaller passes: eight calls of 512 tokens with max_batch_tokens far above them, the device's memory for temporaries held to four calls' (the test hook temp_test, from the plugin's own bound on one call's: temp_bytes), so a pass of eight is refused and one of four is not. The weight is Float16: ggml-cuda converts the Float32 activation of a 16-bit product in its temporaries, where a Float32 x Float32 product converts nothing (compiler 4: the bound counts none for it, and the test's Float32 product had no temporaries to refuse): each call gets its result alone (to 1e-5), none fails, the passes are smaller. The 27B AWQ's pass of eight prompts' chunks (5325 tokens) was let run on its values' measure alone, did not fit, and failed every request in it
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
use function Skein\setup_async;

ini_set('memory_limit', '2G');
$n = 1024; $t = 512;
$x = new Input('x', DType::Float32, ['batch', 'seq', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 64, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n])->convert(DType::Float16);
$g = new Graph(['y' => new Tanh(new MatMul($x, $m))]);
$in = fn(int $k) => Buffer::fromString(pack('f*', ...array_map(fn($i) => cos($k + $i * 0.01), range(1, $t * $n))))->view(DType::Float32, [1, $t, $n]);
$opts = ['device' => 'ggml-cuda:0', 'async_min_ns' => 0, 'pass_delay_us' => 'ggml-cuda:0=20000'];
/* each call alone, in a project without the hook (the device's temporaries grow to one call's) */
$one = new Project(backend: 'ggml', options: $opts);
$alone = [];
for ($k = 0; $k < 8; $k++) $alone[$k] = $one->compute($g, ['x' => $in($k)])[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
/* (the cap from the plugin's figure, not a size by hand: 8 MiB was more than one call's Float32 product, until its bound counted it 0) */
$tb = max(array_map(fn($pl) => (int)($pl['backend_info']['temp_bytes'] ?? 0), $one->stats($g)['plans'] ?? [['backend_info' => []]]));
if ($tb <= 0) echo "one call's plan reports no temporaries: nothing to refuse\n";
$p = new Project(backend: 'ggml', maxBatch: 16, maxBatchTokens: 1 << 20, options: $opts + ['temp_test' => 4 * $tb]);
$p->compute($g, ['x' => $in(0)]);   /* (one call's plan) */
setup_async(fn($s) => Fiber::suspend($s));
$ins = array_map($in, range(0, 7));   /* (made before: made in each fiber, they took longer than a pass, and the calls came one at a time) */
$got = $err = $fibers = $streams = [];
for ($k = 0; $k < 8; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $ins, $k, &$got, &$err) {
    try { $got[$k] = $p->compute($g, ['x' => $ins[$k]])[0]->to(Buffers\CpuDevice::get())->jsonSerialize(); } catch (Throwable $e) { $err[$k] = $e->getMessage(); }
});
foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 60)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
$same = 0;   /* (to 1e-5: a pass of several calls' rows is another product's kernels than one call's) */
foreach ($got as $k => $v) { $d = 0; foreach ($v[0] as $i => $row) foreach ($row as $j => $y) $d = max($d, abs($y - $alone[$k][0][$i][$j])); $same += $d < 1e-5; }
$b = $p->stats($g)['batching'];
echo count($got), " calls done, ", count($err), " failed", $err ? ' (' . reset($err) . ')' : '', "; ", $same, " as alone\n";
echo "refused and split: ", $b['refused_splits'] > 0 ? 'yes' : 'no', "; passes of fewer calls than 8: ", max(array_keys($b['batch_rows'])) < 8 ? 'yes' : 'no', "\n";
?>
--EXPECT--
8 calls done, 0 failed; 8 as alone
refused and split: yes; passes of fewer calls than 8: yes
