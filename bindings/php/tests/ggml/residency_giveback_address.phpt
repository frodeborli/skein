--TEST--
ggml: (residency) a tensor given back to the host leaves no mark at its old address: a run that binds a tensor at that address later (a view of the weight's storage on the card, taken while it was resident) is not taken for state to bring back (compiler round 4: cand10's skein-std crashed in a project's lease at such a mark, a null backend; residency_demote.phpt's steps first, A reads a 256 MB host weight run after run (it becomes resident), then a second graph B is compiled in the same project under a budget that holds B alone but not B beside A's weight: the compile that runs out of memory asks the weight back, the run is made again on PHP's thread and B computes right, A's weight is host memory again, and A still computes right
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
    if (Skein\resident($wa)) break;
}
echo "A is right: ", abs($y - $r * $c) < 1 ? 'yes' : "NO ($y)", "\n";
echo "A's weight is on the card: ", Skein\resident($wa) ? 'yes' : 'no', "\n";
$part = $wa->buffer->view(DType::Float32, [64, 64]);   // (the first rows of A's weight, a view of its storage: on the card, at the address A's copy there has)
$yb = $p->compute($gb, $xb)[0]->toArray()[0][0];   // (the compile runs out of memory beside A's weight)
echo "B is right: ", $yb === 1024.0 ? 'yes' : "NO ($yb)", "\n";
echo "A's weight is on the host again: ", Skein\resident($wa) ? 'no' : 'yes', "\n";
$gs = new Graph(['y' => new Sum(new Input('w', DType::Float32, [64, 64]))]);
$y = $p->compute($gs, ['w' => $part])[0]->toArray();
echo "A view of the first rows: ", $y == 4096.0 ? 'yes' : "NO ($y)", "\n";
unset($part);
$y = $p->compute($ga, ['w' => $wa])[0]->toArray();
echo "A is still right: ", abs($y - $r * $c) < 1 ? 'yes' : "NO ($y)", "\n";
?>
--EXPECT--
B alone fits a budget: yes
A is right: yes
A's weight is on the card: yes
B is right: yes
A's weight is on the host again: yes
A view of the first rows: yes
A is still right: yes
