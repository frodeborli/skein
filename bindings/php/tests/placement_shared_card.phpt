--TEST--
placement: two targets on one physical device (ggml-cuda:0 and ggml-vulkan:0 on one card: the same physical id) share one memory, the smaller of the sizes they report; listing both does not double the card's memory
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\MatMul;

function zeros(array $shape): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape); }
$h = new Input('x', DType::Float32, ['n', 1024]);
for ($i = 0; $i < 12; $i++) $h = new MatMul($h, zeros([1024, 1024])) + 1.0;   // 48 MB of weights
$g = (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]);
foreach ([['card0', 'card0'], ['card0', 'card1']] as [$pa, $pb]) {
    $sim = ['a' => ['kind' => 'cuda', 'memory' => '40M', 'phys' => $pa, 'backend' => 'ggml'], 'b' => ['kind' => 'vulkan', 'memory' => '44M', 'phys' => $pb, 'backend' => 'ggml']];
    try {
        $p = (new Skein\Project(backend: 'auto', options: ['devices' => ['a', 'b'], 'simulate' => $sim]))->placement($g);
        echo "$pa/$pb: ", implode(' > ', array_map(fn($s) => "{$s['device']}(" . ($s['op_counts']['matmul'] ?? 0) . ')', $p['stages'])), "\n";
    } catch (Skein\DoesNotFitException $e) { echo "$pa/$pb: does not fit\n"; }
}
?>
--EXPECT--
card0/card0: does not fit
card0/card1: a(9) > b(3)
