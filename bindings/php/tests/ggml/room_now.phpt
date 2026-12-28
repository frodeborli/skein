--TEST--
ggml-cuda (cleanup 4): a run's plan takes what is free on the card when it is made. A tensor of 1 GiB held on the card outside any plan lowers the next plan's room (its stage's "available") by 1 GiB before its first compile, and the room is back when the tensor goes. Before, the room was the card's memory x 0.96 less 544 MiB whatever else held it, and a plan learned the rest only from an allocation that failed (and its project remembered that figure until a graph was released)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip reads the card\'s free memory: runs in the serial pass (other tests hold memory on the card meanwhile)'); if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, MatMul, Exp, Project};
$K = 512;
$W = Buffer::fromString(str_repeat(pack('v', 0x3400), $K * $K))->view(DType::Float16, [$K, $K]);
/* the room of a new program's plan, made by its first run (placement() of a graph that ran: the plan it runs). A program of other rows each time:
 * graphs of one structure and the same captured tensors share a plan (the plan cache), and this one would run the plan made for the first */
$rows = 64;
$room = function () use ($K, $W, &$rows): int {
    $rows++;
    $in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * $rows))->view(DType::Float32, [$rows, $K])];
    $g = new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, [$rows, $K])), $W)]);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0']]);   // (placed: one device alone is no placement)
    $p->compute($g, $in);
    foreach ($p->placement($g, $in)['stages'] as $s) if ($s['target'] === 'ggml:ggml-cuda:0') return $s['available'];   // (asked at the sizes it ran: the plan it runs)
    return -1;
};
$d = new Skein\ggml\Device('ggml-cuda:0');
$one = Buffer::fromString(str_repeat(pack('f', 0.0), 1 << 28))->view(DType::Float32, [1 << 28]);
/* other processes may take or give back memory on the card meanwhile (a training run beside, the gates' tests): tried again, for up to 60 s, until a
 * try meets a quiet card. The claim stands in every try that does: what is asserted is the same, a bug fails them all */
$last = '';
$lowered = $back = false;
for ($try = 0, $t0 = microtime(true); microtime(true) - $t0 < 60 && !($lowered && $back); $try++) {
    $a = $room();
    $held = $one->to($d);
    $b = $room();
    unset($held);
    $c = $room();
    $lowered = abs(($a - $b) - (1 << 30)) < (64 << 20);
    $back = abs($c - $a) < (64 << 20);
    if (!($lowered && $back)) $last = sprintf("try %d: %.0f, %.0f with the tensor, %.0f after (MiB)\n", $try, $a / 1048576, $b / 1048576, $c / 1048576);
}
if (!($lowered && $back)) fprintf(STDERR, "%s", $last);   /* (only the last try is told: a try that was disturbed is not a failure, and stderr is part of the output) */
echo "1 GiB held on the card lowers the next plan's room by 1 GiB (within 64 MiB): ", $lowered ? 'yes' : 'no', "\n";
echo "the room is back when it goes (within 64 MiB): ", $back ? 'yes' : 'no', "\n";
?>
--EXPECT--
1 GiB held on the card lowers the next plan's room by 1 GiB (within 64 MiB): yes
the room is back when it goes (within 64 MiB): yes
