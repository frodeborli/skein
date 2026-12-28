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
// (the caches of a run that is the last one's again: the inputs found by the places they had among the bindings, the results written into inputs'
// memory found by the addresses they had, the key of the run's graph) must not outlive a change: the bindings in another order, and two states
// handed over under each other's names, each run's results right
$n = 6;
$x = []; $outs = []; $buf = [];
for ($i = 0; $i < $n; $i++) {
    $x["s$i"] = new Input("s$i", DType::Float32, [4]);
    $outs["s$i"] = $x["s$i"] * 0.5 + 1.0;
    $buf["s$i"] = Buffer::fromString(pack('g*', $i + 1, 2, 3, 4))->view(DType::Float32, [4]);
}
$g = new Graph($outs);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$want = [];
foreach ($buf as $k => $t) $want[$k] = array_map(fn($v) => (float)$v, $t->jsonSerialize());
$step = function (array $in) use ($p, $g, &$want) {   // (each buffer becomes f(its own values), whatever name it is given)
    $p->computeInto($g, $in, $in);
    foreach ($in as $name => $t) {
        $k = array_search($t, $GLOBALS['buf'], true);
        $want[$k] = array_map(fn($v) => $v * 0.5 + 1.0, $want[$k]);
    }
};
for ($r = 0; $r < 3; $r++) $step($buf);                         // (the same bindings: the caches are made and used)
for ($r = 0; $r < 3; $r++) $step(array_reverse($buf, true));    // (the places of the inputs among the bindings differ from the last runs')
$swapped = $buf; [$swapped['s0'], $swapped['s1']] = [$buf['s1'], $buf['s0']];
for ($r = 0; $r < 3; $r++) $step($swapped);                     // (s0 and s1 are each other's memory)
for ($r = 0; $r < 3; $r++) $step($buf);
$bad = [];
foreach ($buf as $k => $t) foreach ($t->jsonSerialize() as $j => $v) if (abs($v - $want[$k][$j]) > 1e-4) $bad[] = "{$k}[$j]: $v, not " . $want[$k][$j];
echo $bad ? implode("\n", $bad) : "right after the bindings changed order and owners", "\n";
?>
--EXPECT--
linear: 4x the states, under 6x the time
right after the bindings changed order and owners
