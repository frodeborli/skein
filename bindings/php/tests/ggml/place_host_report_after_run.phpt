--TEST--
placement (compiler round 16): the report of the plan that runs is not refused for the host memory that plan itself holds. Asked for its placement after its first step, a training step whose CPU stage needs 37 GB of host memory threw DoesNotFitException ("the process may still take 24.47 GB"): the plan's own memory was counted as held and as needed again, in a process that went on running it. A plan not made yet is still refused
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$N = 2048;
$x = Buffer::fromString(str_repeat(pack('g', 0.5), $N * $N))->view(DType::Float32, [$N, $N]);   // 16 MB in host memory
$in = new Input('x', DType::Float32, ['n', $N]);   // (a size known at the run: placement($g) then reports the plan of the last run)
$g = new Graph(['y' => (($in * 2.0 + 1.0) * 3.0 - $in) * 0.5]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
[$y] = array_values($p->compute($g, ['x' => $x]));
echo "ran: ", $y[5][7], "\n";
putenv('SKEIN_TEST_HOST_HELD=' . (1 << 60));   // the test hook for what the process holds: now nothing is left under its limit, whatever that is
try {
    $r = $p->placement($g);
    echo "the plan that runs is reported: ", count($r['stages']), " stage on ", $r['stages'][0]['device'], "\n";
} catch (Skein\DoesNotFitException $e) {
    echo "REFUSED: ", $e->getMessage(), "\n";
}
[$y] = array_values($p->compute($g, ['x' => $x]));
echo "and runs again: ", $y[5][7], "\n";
try {   // another program is a plan to make: refused as before, in a report and in a run
    $g2 = new Graph(['y' => ($in * 4.0 + 2.0) * $in]);
    $p->placement($g2, ['x' => $x]);
    echo "A PLAN NOT MADE YET WAS REPORTED\n";
} catch (Skein\DoesNotFitException $e) {
    echo "a plan not made yet is refused: ", str_contains($e->getMessage(), 'ggml:ggml-cpu:0') ? 'names the device' : $e->getMessage(), "\n";
}
?>
--EXPECT--
ran: 2.75
the plan that runs is reported: 1 stage on ggml-cpu:0
and runs again: 2.75
a plan not made yet is refused: names the device
