--TEST--
placement + ggml (perf2): the host's time of a placed run grows with its inputs and results, not with their square. A training step binds every
weight and moment and writes each back into its own tensor; with 461 of them (a 12-layer transformer's AdamW step) the run looked each input up
among all bindings (prepare), each result's destination among all inputs, results and in-place pairs (the ggml plugin's binding, three times)
and among all program outputs (the placement's stage): some 4 ms of host time a step, against a GPU step of 80 ms. Here a graph of n small states,
each updated in place: the time of a run at 4n against n, a ratio of 4 for linear growth (16 for quadratic; 9.8 before, 4.1 after)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs alone'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$time = function (int $n): float {
    $outs = []; $in = []; $into = [];
    for ($i = 0; $i < $n; $i++) {
        $x = new Input("s$i", DType::Float32, [4]);
        $outs["s$i"] = $x * 0.5 + 1.0;
        $in["s$i"] = $into["s$i"] = Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [4]);
    }
    $g = new Graph($outs);
    $p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
    for ($r = 0; $r < 3; $r++) $p->computeInto($g, $into, $in);
    $best = INF;
    for ($r = 0; $r < 7; $r++) { $t = hrtime(true); $p->computeInto($g, $into, $in); $best = min($best, (hrtime(true) - $t) / 1e6); }
    return $best;
};
$a = $time(1000);
$b = $time(4000);
$ratio = $b / $a;
echo $ratio < 6 ? "linear: 4x the states, under 6x the time\n" : sprintf("%.1f ms at 1000 states, %.1f ms at 4000: %.1fx\n", $a, $b, $ratio);
?>
--EXPECT--
linear: 4x the states, under 6x the time
