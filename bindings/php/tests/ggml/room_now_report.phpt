--TEST--
ggml-cuda (cleanup): a placement report of a graph that has not run says what a run's plan made now would have on each stage's device ("available_now"): a tensor of 1 GiB held on the card outside any plan lowers it by 1 GiB, and it is back when the tensor goes; the report's own plan ("available") is made against the device's memory and does not move. Before, a report had only "available", the device's memory whatever other processes held, and skein-std's Generator::sizing() sized a run's tokens by it: Qwen4-35B-A3B on the 3090, beside 2 GB other processes held, was given a chunk whose compile at load found no memory for the weights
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
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.0), $K * 64))->view(DType::Float32, [64, $K])];
$g = new Graph(['y' => new MatMul(new Exp(new Input('x', DType::Float32, [64, $K])), $W)]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0']]);
$p->add($g);
/* the card's stage of the report (the graph never runs: every report is a report's plan) */
$card = function () use ($p, $g, $in): array {
    foreach ($p->placement($g, $in)['stages'] as $s) if ($s['target'] === 'ggml:ggml-cuda:0') return [$s['available'], $s['available_now']];
    return [-1, -1];
};
$d = new Skein\ggml\Device('ggml-cuda:0');
$one = Buffer::fromString(str_repeat(pack('f', 0.0), 1 << 28))->view(DType::Float32, [1 << 28]);
/* other processes may take or give back memory on the card meanwhile (a training run beside, the gates' tests): tried again, for up to 60 s, until a
 * try meets a quiet card. The claim stands in every try that does: what is asserted is the same, a bug fails them all */
$last = '';
$lowered = $back = $fixed = $below = false;
for ($try = 0, $t0 = microtime(true); microtime(true) - $t0 < 60 && !($lowered && $back && $fixed && $below); $try++) {
    [$a, $an] = $card();
    $held = $one->to($d);
    [$b, $bn] = $card();
    unset($held);
    [$c, $cn] = $card();
    $lowered = abs(($an - $bn) - (1 << 30)) < (64 << 20);
    $back = abs($cn - $an) < (64 << 20);
    $fixed = $a === $b && $b === $c;
    $below = $an <= $a;
    if (!($lowered && $back && $fixed && $below)) $last = sprintf("try %d: available %.0f, %.0f, %.0f; available_now %.0f, %.0f with the tensor, %.0f after (MiB)\n", $try, $a / 1048576, $b / 1048576, $c / 1048576, $an / 1048576, $bn / 1048576, $cn / 1048576);
}
if (!($lowered && $back && $fixed && $below)) fprintf(STDERR, "%s", $last);   /* (only the last try is told: a try that was disturbed is not a failure, and stderr is part of the output) */
echo "1 GiB held on the card lowers the report's available_now by 1 GiB (within 64 MiB): ", $lowered ? 'yes' : 'no', "\n";
echo "it is back when it goes (within 64 MiB): ", $back ? 'yes' : 'no', "\n";
echo "the report's own plan (available) does not move: ", $fixed ? 'yes' : 'no', "\n";
echo "available_now is at most available: ", $below ? 'yes' : 'no', "\n";
?>
--EXPECT--
1 GiB held on the card lowers the report's available_now by 1 GiB (within 64 MiB): yes
it is back when it goes (within 64 MiB): yes
the report's own plan (available) does not move: yes
available_now is at most available: yes
