--TEST--
ggml: (residency) a tensor made resident on the card goes back to the host when another model needs the room: a graph A reads a 256 MB host weight run after run (it becomes resident), then a second graph B is compiled in the same project under a budget that holds B alone but not B beside A's weight: the compile that runs out of memory asks the weight back, the run is made again on PHP's thread and B computes right, A's weight is host memory again, and A still computes right
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc'))) die('skip no device that is not host memory'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Sum, MatMul, Exp};

$gpu = array_values(array_filter(Skein\backends()['ggml'], fn($d) => !str_starts_with($d, 'ggml-cpu') && !str_starts_with($d, 'ggml-rpc')))[0];
[$r, $c] = [8192, 8192];
$wa = Buffer::fromString(str_repeat(pack('f', 1.0), $r * $c))->view(DType::Float32, [$r, $c]);   // 256 MB
$ga = new Graph(['y' => new Sum(new Input('w', DType::Float32, [$r, $c]))]);
$K = 4096; $M = 8192;
$W = Buffer::fromString(str_repeat(pack('f', 0.25), $K * $K))->view(DType::Float32, [$K, $K]);
$gb = new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, [$M, $K])), $W)]);
$xb = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * $M))->view(DType::Float32, [$M, $K])];
$mk = fn(int $mb) => new Project([$gpu => ['budget' => $mb . 'M']]);
// the smallest budget (8 MB steps) that holds B alone, whatever the card keeps for itself
$alone = null;
for ($mb = 128; $mb <= 2048 && $alone === null; $mb += 8) {
    try { $mk($mb)->compute($gb, $xb); $alone = $mb; } catch (Skein\DoesNotFitException) {}
}
echo "B alone fits a budget: ", $alone !== null ? 'yes' : 'no', "\n";
// the smallest budget from there at which A's weight is made resident (room for it): B beside it is then the tightest it can be
$mkA = fn() => Buffer::fromString(str_repeat(pack('f', 1.0), $r * $c))->view(DType::Float32, [$r, $c]);
for ($mb = $alone; $mb <= $alone + 512; $mb += 8) {
    $p = $mk($mb); $wa = $mkA();
    for ($i = 0; $i < 6; $i++) $y = $p->compute($ga, ['w' => $wa])[0]->toArray();
    if (!$wa->buffer->isHostAccessible()) break;
}
echo "A is right: ", abs($y - $r * $c) < 1 ? 'yes' : "NO ($y)", "\n";
echo "A's weight is on the card: ", $wa->buffer->isHostAccessible() ? 'no' : 'yes', "\n";
$yb = $p->compute($gb, $xb)[0]->toArray()[0][0];   // (the compile runs out of memory beside A's weight)
echo "B is right: ", $yb === 1024.0 ? 'yes' : "NO ($yb)", "\n";
echo "A's weight is on the host again: ", $wa->buffer->isHostAccessible() ? 'yes' : 'no', "\n";
$y = $p->compute($ga, ['w' => $wa])[0]->toArray();
echo "A is still right: ", abs($y - $r * $c) < 1 ? 'yes' : "NO ($y)", "\n";
?>
--EXPECT--
B alone fits a budget: yes
A is right: yes
A's weight is on the card: yes
B is right: yes
A's weight is on the host again: yes
A is still right: yes
