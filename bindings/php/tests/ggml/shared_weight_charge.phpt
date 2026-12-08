--TEST--
ggml: weights shared between plans at tensor granularity (ternary round 9): a plan that finds one small weight in another plan's weight memory is charged the bytes of that weight, not the other plan's whole buffer (round 8: a stage plan sharing a 1 MiB mask with an unrelated plan was charged its 1.9 GB), in memory() of the recipe and of the project; moving its weights off leaves the other plan's alone (it read 1 MiB of them, and the other plan had to bring them back); the memory lives while either reads it, the results stay right
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
foreach (Skein\backends()['ggml'] as $d) if (!preg_match('/^ggml-(cpu|metal|rpc)/', $d)) exit;
die('skip no ggml device with memory of its own (weights in host memory are read where they are: nothing is shared)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Add};
$f32 = fn(array $s, callable $f) => Buffer::fromString(pack('g*', ...array_map($f, range(0, array_product($s) - 1))))->view(DType::Float32, $s);
$host = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); return $t->jsonSerialize(); };
$dev = null;
foreach (Skein\backends()['ggml'] as $d) if (!preg_match('/^ggml-(cpu|metal|rpc)/', $d)) { $dev = $d; break; }
$big = $f32([512, 1024], fn($i) => ($i % 7) * 0.01);   // 2 MiB
$small = $f32([1024], fn($i) => $i * 0.001);          // 4 KiB
$x = new Input('x', DType::Float32, [1, 512]);
$xs = new Input('x', DType::Float32, [1, 1024]);
$A = new Graph(['y' => new Add(new MatMul($x, $big), $small)]);   // owns both weights
$B = new Graph(['z' => new Add($xs, $small)]);                    // reads the small one only
$pa = new Project("ggml:$dev");
$pb = new Project("ggml:$dev");
$in = ['x' => $f32([1, 512], fn($i) => 1.0)];
$ya = $host($pa->compute($A, $in)[0]);
$zb = $host($pb->compute($B, ['x' => $f32([1, 1024], fn($i) => 1.0)])[0]);
$w = fn(Project $p, Graph $g) => array_values($p->memory($g))[0]['weights'];
$wa = $w($pa, $A); $wb = $w($pb, $B);
echo "A: ", $wa >= 2 * 1048576 ? "its weights (2 MiB and more)" : "$wa bytes", "\n";
echo "B: ", $wb <= 65536 ? "the small weight's bytes" : "$wb bytes (charged more than it reads)", "\n";
$pw = $pb->memory()['devices'][0]['held']['weights'] ?? null;
echo "B's project: ", $pw !== null && $pw <= 65536 ? "the small weight's bytes" : var_export($pw, true) . " bytes", "\n";
// B's weights moved off: A's memory stays on the device (B reads 4 KiB of its 2 MiB)
$pb->reside($B, 'host');
echo "A resident after B moved off: ", var_export(array_values($pa->memory($A))[0]['resident'], true), "\n";
echo "B again: ", $host($pb->compute($B, ['x' => $f32([1, 1024], fn($i) => 1.0)])[0]) === $zb ? 'the same' : 'other', "\n";
// A gone: B still reads the weight where it is
unset($pa, $A);
gc_collect_cycles();
echo "B after A is gone: ", $host($pb->compute($B, ['x' => $f32([1, 1024], fn($i) => 1.0)])[0]) === $zb ? 'the same' : 'other', "\n";
echo "A's result: ", abs($ya[0][3] - (array_sum(array_map(fn($r) => ($r * 1024 + 3) % 7 * 0.01, range(0, 511))) + 0.003)) < 1e-3 ? 'right' : 'wrong', "\n";
--EXPECT--
A: its weights (2 MiB and more)
B: the small weight's bytes
B's project: the small weight's bytes
A resident after B moved off: true
B again: the same
B after A is gone: the same
A's result: right
