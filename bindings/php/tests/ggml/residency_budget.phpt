--TEST--
ggml: (residency) a host Tensor a plan reads in run after run becomes resident only where the project's budget for the device has room for it: with room for one of two weights, the first is made resident and the second stays on the host; both still compute right
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
$n = 256 * 256;   // 256 KB each
$mk = fn(float $v) => Buffer::fromString(pack('f*', ...array_fill(0, $n, $v)))->view(DType::Float32, [256, 256]);
$w1 = $mk(1.0); $w2 = $mk(2.0);
$g1 = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 2.0 + new Input('b', DType::Float32, [256, 256]))]);
$g2 = new Graph(['y' => new Sum(new Input('w', DType::Float32, [256, 256]) * 3.0 + new Input('b', DType::Float32, [256, 256]))]);
// a budget of 700 KB on the device: the weights and state the project holds there are counted against it, and a tensor made resident is state
$p = new Project(backend: 'ggml', options: ['devices' => ["ggml:$gpu" => 700 * 1024, 'reference:cpu']]);
for ($run = 0; $run < 8; $run++) {
    $b = $mk((float)$run);
    $y1 = $p->compute($g1, ['w' => $w1, 'b' => $b])[0]->toArray();
    $y2 = $p->compute($g2, ['w' => $w2, 'b' => $b])[0]->toArray();
    $ok = abs($y1 - $n * (2.0 + $run)) < 1e-3 * $n * 10 && abs($y2 - $n * (6.0 + $run)) < 1e-3 * $n * 10;
    if (!$ok) echo "run $run: WRONG $y1 $y2\n";
}
echo "the first weight is on the device: ", $w1->buffer->isHostAccessible() ? 'no' : 'yes', "\n";
echo "the second is not (the budget has no room for both): ", $w2->buffer->isHostAccessible() ? 'yes' : 'NO', "\n";
?>
--EXPECT--
the first weight is on the device: yes
the second is not (the budget has no room for both): yes
