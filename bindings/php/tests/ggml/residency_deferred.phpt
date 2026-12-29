--TEST--
ggml: (residency) a host tensor a plan reads in run after run becomes resident also when every run is deferred (Skein\defer_runs(true) from the first step): the weights of a training loop that never waits for a step stay on the device, as in a loop that does
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no CUDA device'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')))[0];
$dev = new Skein\ggml\Device($gpu);
$n = 256;
$mk = fn(float $v) => Buffer::fromString(pack('g*', ...array_fill(0, $n * $n, $v)))->view(DType::Float32, [$n, $n]);
$w = $mk(1.0);
$g = new Graph(['y' => new Input('w', DType::Float32, [$n, $n]) * 2.0 + new Input('b', DType::Float32, [$n, $n])]);
$p = new Project(backend: 'ggml', options: ['device' => $gpu]);
$out = $mk(0.0)->to($dev);
$was = Skein\defer_runs(true);
for ($run = 0; $run < 12; $run++) $p->computeInto($g, ['y' => $out], ['w' => $w, 'b' => $mk((float)$run)]);
Skein\defer_runs($was);
Skein\ready($out);
echo "the weight is on the device: ", Skein\resident($w) ? 'yes' : 'NO, host memory', "\n";
echo "the last result is right: ", abs($out->to(CpuDevice::get())->toArray()[0][0] - 13.0) < 1e-4 ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the weight is on the device: yes
the last result is right: yes
