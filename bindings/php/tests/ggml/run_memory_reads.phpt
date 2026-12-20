--TEST--
ggml-cuda: a plan without a node of the plugin's own does not read the device's free memory at every run (compiler round 3). The read (cudaMemGetInfo, about 1 ms) guards ggml-cuda's making of a CUDA graph, which happens at the second run in a row with the same properties; it was made before every run, so tanh of 576 elements took 980 us a run and takes 45. Fifty runs: the memory read at the first runs only; a run with other operands (another key) reads it again
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda');
if (getenv('SKEIN_GGML_RUN_GRAPHS') !== false) die('skip the default run path only'); ?>
--ENV--
SKEIN_FUSE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Tanh};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$D0 = new Skein\ggml\Device($cuda);
$T32 = fn(array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [9, 64]);
$a = $T32(array_fill(0, 576, 0.5))->to($D0); $b = $T32(array_fill(0, 576, 0.25))->to($D0);
$g = new Graph(['y' => new Tanh(new Input('x', DType::Float32, [9, 64]))]);
$p = new Project(backend: 'ggml', options: ['device' => $cuda]);
$reads = fn() => $p->stats($g)['plans'][0]['backend_info']['run_memory_reads'];
$val = fn($o) => round(unpack('g', $o[0]->to(CpuDevice::get())->buffer->toString())[1], 4);
for ($i = 0; $i < 50; $i++) $o = $p->compute($g, ['x' => $a]);
$r1 = $reads(); echo "50 runs: ", $val($o), ", memory read ", $r1 <= 3 ? 'at the first runs only' : "$r1 times", "\n";
$o = $p->compute($g, ['x' => $b]); $r2 = $reads();
echo "another operand: ", $val($o), ", memory read ", $r2 > $r1 ? 'again' : 'not again', "\n";
for ($i = 0; $i < 50; $i++) $o = $p->compute($g, ['x' => $b]);
$r3 = $reads(); echo "50 runs more: ", $val($o), ", memory read ", $r3 - $r2 <= 3 ? 'at the first runs only' : ($r3 - $r2) . ' times', "\n";
?>
--EXPECT--
50 runs: 0.4621, memory read at the first runs only
another operand: 0.2449, memory read again
50 runs more: 0.2449, memory read at the first runs only
