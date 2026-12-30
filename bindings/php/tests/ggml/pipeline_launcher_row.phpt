--TEST--
ggml: a pipeline of two stages whose passes have a fixed cost (20 ms, more where the machine is busy), 8 callers making one-row calls in a loop: the groups the rows form stay as they are (the first stage runs passes of at most two sizes, at most two a step) and every result equals the one device's. A pass that the arrival of a call's row started (inside that call's run) did not know the row's piece: neither the next stage nor the first expected it back, the first stage ran the rest of its group without it, and the row joined the next group a pass later. The groups changed every few steps (stage 0 ran passes of 6 or 7 sizes in 20 steps), and with 32 callers (pipeline_groups) steps of 300 ms came among those of 200. And a caller back that the host held up for a millisecond was given up (the turnaround, four deviations and a millisecond): now as a graph on one device gives up its callers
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
$C = 8; $steps = 20;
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
/* the passes' fixed cost, 20 ms where the machine is idle: at least 6 times the step's own cost (at most 1 s) */
$delay = (int)min(1000000, max(20000, 6e6 * $base));
/* The passes counted, not their timing. On a loaded machine the callers settle in another formation (all 8 together, 2 and 6, 1 and 7: each a stable
 * two groups a step) and a few passes of other sizes come while they settle ({"1":22,"6":1,"7":19}, {"1":3,"2":1,"6":1,"7":2,"8":17},
 * {"1":3,"2":19,"5":1,"6":18,"7":1}). Where the groups changed (the fault above) the passes of other sizes than the two commonest were 8 to 24 of 42
 * (6 runs), the rest of the sizes 1 to 7 spread. So: the groups stayed as they formed when at most 6 passes are not of the two commonest sizes (or
 * the callers are all in one group, the passes fewer than a step and a half), and at most two a step. Where a run settled badly (a caller held up
 * across a pass is the host's, not the pipeline's) it is made again, up to three times: the fault gave an unstable run every time */
$ok = false; $d = 0; $hist = '';
for ($attempt = 0; $attempt < 3 && !$ok; $attempt++) {
    $two = $pipe($delay);
    $two->compute($g, ['x' => $row(0)]);
    [$got] = $drive($two);
    $st = $two->stats($g)['pipeline']['stages'];
    $d = 0;
    foreach ([0, 3, 7] as $k) foreach ($got[$k] as $r => $v) foreach ($host($plain->compute($g, ['x' => $row($k * 100 + $r)])[0])[0] as $j => $w) $d = max($d, abs($v[$j] - $w));
    $sizes = $st[0]['batch_rows'];
    $hist = json_encode([$st[0]['batch_rows'], $st[1]['batch_rows']]);
    $n_passes = array_sum($sizes);
    rsort($sizes);
    $strays = $n_passes - ($sizes[0] ?? 0) - ($sizes[1] ?? 0);
    $ok = ($strays <= 6 || $n_passes <= 1.5 * $steps) && $n_passes <= 2 * $steps + 2;
}
echo "results: ", $d < 2e-3 ? 'as on one device' : "differ by $d", "\n";
echo "groups: ", $ok ? 'stay as they formed' : $hist, "\n";
?>
--EXPECT--
results: as on one device
groups: stay as they formed
