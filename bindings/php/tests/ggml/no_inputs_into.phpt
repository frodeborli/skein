--TEST--
ggml (round 103): a plan without inputs (its results computed from captured tensors only) computed into destinations in a device's memory: right values on every ggml device (the plan's list of results given twice was made only when it had inputs, and a destination on the device read past its end: a segfault in a Qwen3.8-27B prefill on a ggml-rpc device)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip backend not available'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Project, Add, Tanh};
$c = Buffer::fromString(pack('f*', 0.5, -1.0, 2.0, 0.25))->view(DType::Float32, [4]);
$g = new Graph(['a' => new Tanh($c), 'b' => new Add($c, $c)]);
$bad = [];
foreach (Skein\backends()['ggml'] as $d) {
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $dev = new Skein\ggml\Device($d);
    $a = (new Buffer(16))->view(DType::Float32, [4])->to($dev);
    $b = (new Buffer(16))->view(DType::Float32, [4])->to($dev);
    for ($r = 0; $r < 2; $r++) $p->computeInto($g, ['a' => $a, 'b' => $b]);
    $ga = $a->to(\Buffers\CpuDevice::get())->jsonSerialize(); $gb = $b->to(\Buffers\CpuDevice::get())->jsonSerialize();
    foreach ([0.5, -1.0, 2.0, 0.25] as $i => $x) if (abs($ga[$i] - tanh($x)) > 1e-3 || abs($gb[$i] - 2 * $x) > 1e-6) $bad[$d] = true;
}
echo $bad ? 'wrong on ' . implode(', ', array_keys($bad)) : 'right on every device', "\n";
?>
--EXPECT--
right on every device
