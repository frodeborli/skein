--TEST--
ggml: (round 103) a pipeline of two stages whose passes have a large fixed cost (100 ms each, more where the machine is busy: the plugin's test hook pass_delay_us), 32 callers that make one-row calls in a loop: the rows settle into at most 3 groups (passes of the second stage at most 3 a step), and the steady rate (after a warm-up the test measures, before the wind-down) is within 15% of the ideal (C rows a step, a step one pass of each stage's fixed cost on top of what a step costs without it, measured in the same run under the same load); every result equals the one device's. On a Mac the stages idled, each waiting for rows held in the other's queue (72 rows a second against 140): a stage now waits only for rows in a pass that runs, callers coming back, or the queue of the stage before, and only when it finishes all of them sooner (summed completion times). Before, the groups merged into one when the first stage waited for the rows coming back around the pipeline (the stages then took turns idling), or fragmented when a stage measured at one size took a larger pass to cost in proportion
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || count(Skein\backends()['ggml'] ?? []) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, MatMul, Sigmoid, Tanh};
use function Skein\setup_async;

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

$devs = Skein\backends()['ggml'];
$cpu = in_array('ggml-cpu:0', $devs) ? 'ggml-cpu:0' : end($devs);
$d0 = array_values(array_filter($devs, fn($d) => $d !== $cpu))[0]; $d1 = $cpu;
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
for ($i = 0; $i < 3; $i++) $a = new Sigmoid(new Add(new MatMul($a, $m), 0.02));
$g = new Graph(['y' => $a]);
$plain = new Project(backend: 'ggml', options: ['device' => $cpu]);
$pipe = fn(int $delay) => new Project(backend: 'auto', options: ['async_min_ns' => 0, 'devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1"],
    'stage_options' => ['ggml' => ['pass_delay_us' => "$d0=$delay;$d1=$delay"]]]);
$host = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);

setup_async(fn($s) => Fiber::suspend($s));
$C = 32; $steps = 40;
/* C callers each making $steps one-row calls in a loop on $proj: [the results by caller, per step when the last caller finished it] */
$drive = function (Project $proj) use ($g, $host, $row, $C, $steps): array {
    $done = array_fill(0, $steps, 0.0);
    $fibers = $streams = $got = [];
    for ($k = 0; $k < $C; $k++) {
        $fibers[$k] = new Fiber(function () use ($proj, $g, $host, $row, $k, $steps, &$done) {
            $out = [];
            for ($r = 0; $r < $steps; $r++) { $out[] = $host($proj->compute($g, ['x' => $row($k * 100 + $r)])[0])[0]; $done[$r] = max($done[$r], hrtime(true) / 1e9); }
            return $out;
        });
    }
    foreach ($fibers as $k => $f) $streams[$k] = $f->start();
    while ($fibers) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) {
            $s = $fibers[$k]->resume();
            if ($fibers[$k]->isTerminated()) { $got[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
        }
    }
    return [$got, $done];
};
/* what a step costs on this machine as it is, now: the same callers on the same pipeline with passes of no fixed cost (the callers' work, the threads' wake-ups, the
 * stages' computing: a few ms on an idle machine, most of a step on a busy one) */
$zero = $pipe(0);
$zero->compute($g, ['x' => $row(0)]);
[, $zdone] = $drive($zero);
$zi = [];
for ($r = 1; $r < $steps; $r++) $zi[] = $zdone[$r] - $zdone[$r - 1];
sort($zi);
$base = $zi[intdiv(count($zi), 2)];
/* the passes' fixed cost, 100 ms where the machine is idle: at least 6 times the step's own cost (at most 1 s), so that the fixed costs, which the groups are
 * about, are most of a step wherever this runs */
$delay = (int)min(1000000, max(100000, 6e6 * $base));
$two = $pipe($delay);
$two->compute($g, ['x' => $row(0)]);
[$got, $done] = $drive($two);
$st = $two->stats($g)['pipeline']['stages'];
$d = 0;
foreach ([0, 13, 31] as $k) foreach ($got[$k] as $r => $v) foreach ($host($plain->compute($g, ['x' => $row($k * 100 + $r)])[0])[0] as $j => $w) $d = max($d, abs($v[$j] - $w));
echo "results: ", $d < 2e-3 ? 'as on one device' : "differ by $d", "\n";
/* the steady rate: from the end of the warm-up, measured (the first step from which the next 5 steps take at most 1.3 times the median step: the
 * groups have settled), to the wind-down (the last 3 steps, the callers finishing); at least 10 steps of it */
$iv = [];
for ($r = 1; $r < $steps; $r++) $iv[$r] = $done[$r] - $done[$r - 1];
$sorted = $iv; sort($sorted);
$med = $sorted[intdiv(count($sorted), 2)];
$end = $steps - 4;
for ($warm = 0; $warm < $end && max(array_slice($iv, $warm, 5)) > 1.3 * $med; $warm++);
$rate = $end - $warm >= 10 ? $C * ($end - $warm) / ($done[$end] - $done[$warm]) : 0;
/* the ideal: a closed loop of C callers, each step one pass of each stage (the fixed cost: a pass of any rows takes as long) on top of what a step costs
 * without it, measured above under the same load, once for each stage; C rows a step at best */
$passes = fn($s) => array_sum($st[$s]['batch_rows']);
$ideal = $C / (2 * $base + 2 * $delay / 1e6);   /* (a row goes through both stages one after the other: each stage's own cost to a step once, as measured) */
echo "groups: ", $passes(1) <= 3 * $steps + 10 ? 'at most 3' : json_encode([$st[0]['batch_rows'], $st[1]['batch_rows']]), "\n";
echo "steady rate: ", $rate >= 0.85 * $ideal ? 'within 15% of the ideal' : sprintf('%.1f rows/s against %.1f (warm-up %d steps)', $rate, $ideal, $warm), "\n";
if (getenv("PG_DEBUG")) fprintf(STDERR, "%s\n", json_encode(array_map(fn($v) => round($v * 1000), $iv)));
if (getenv("PG_DEBUG")) fprintf(STDERR, "warm-up %d steps, rate %.1f, ideal %.1f (step without fixed costs %.0f ms), passes %d %d, overlap waits %d %d, gather %.3f %.3f\n", $warm, $rate, $ideal, $base * 1000, $passes(0), $passes(1), $st[0]['gathered_with_neighbour'], $st[1]['gathered_with_neighbour'], $st[0]['gather_share'], $st[1]['gather_share']);
?>
--EXPECT--
results: as on one device
groups: at most 3
steady rate: within 15% of the ideal
