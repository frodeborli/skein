--TEST--
placement (widen round 11): checking a plan's host stages against what the process still has is cheap when it fits: the allocator is
trimmed (malloc_trim, which walks the heap) only for a plan that would be refused without it. A trim per plan with a host stage made
grad_fd.phpt's thousands of small plans take 128 s instead of 24. placement()'s "host_memory": the process's plans checked, and trims
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$x = Buffer::fromString(str_repeat(pack('g', 0.5), 64))->view(DType::Float32, [8, 8]);
$in = new Input('x', DType::Float32, [8, 8]);
$G = function (int $n) use ($in) { $h = $in; for ($i = 0; $i < $n; $i++) $h = $h * 2.0 + 1.0; return new Graph(['y' => $h]); };   // (a program of its own each)
$hm = fn(int $n) => (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->placement($G($n), ['x' => $x])['host_memory'];
$a = $hm(1);
for ($n = 2; $n <= 40; $n++) $b = $hm($n);
printf("40 small plans: every one checked %s, %d trims\n", var_export($b['checks'] - $a['checks'] >= 39, true), $b['trims'] - $a['trims']);
putenv('SKEIN_TEST_HOST_HELD=' . (1 << 50));   // a plan that does not fit: trimmed once, then refused
try { $hm(41); echo "ran\n"; } catch (Skein\DoesNotFitException $e) { echo "refused\n"; }
putenv('SKEIN_TEST_HOST_HELD');
$c = $hm(42);
printf("trims after the refused plan: %d\n", $c['trims'] - $b['trims']);
?>
--EXPECT--
40 small plans: every one checked true, 0 trims
refused
trims after the refused plan: 1
