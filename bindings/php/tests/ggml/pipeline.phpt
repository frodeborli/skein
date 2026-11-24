--TEST--
ggml: pipelines (a placement over several devices, each stage a graph with its own coalescing queue and limits): results equal the graph on one device at B=1, B=2 and for many rows, whatever the per-stage limits (add(stages: ...) by index or by device); a call larger than a stage's limit runs there in passes, handed on pass by pass; a call that fits a stage's limit is held there until its rows have arrived and runs as one pass (ggml/pipeline3.phpt: three stages); concurrent calls interleave in a stage and each gets its own rows in its order; first come, first served; placement() of a graph with a symbolic batch reads the sizes of the inputs given (tensors)
--SKIPIF--
<?php if (!extension_loaded('skein') || count(Skein\backends()['ggml'] ?? []) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use function Skein\setup_async;
use Skein\{Add, Exp, MatMul, Sigmoid, Tanh};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

/** fibers, a waiter that suspends with the job's stream, stream_select(); returns the results and the order in which the fibers finished */
function run_fibers(array $fns): array
{
    $fibers = $streams = $results = $order = [];
    foreach ($fns as $k => $fn) {
        $fibers[$k] = new Fiber($fn);
        $s = $fibers[$k]->start();
        if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); $order[] = $k; unset($fibers[$k]); } else $streams[$k] = $s;
    }
    while ($fibers) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout: fibers ' . json_encode(array_keys($fibers)) . ' wait for a signal that does not come');
        ksort($r);
        foreach ($r as $k => $_) {
            $s = $fibers[$k]->resume();
            if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); $order[] = $k; unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
        }
    }
    ksort($results);
    return [$results, $order];
}

$devs = Skein\backends()['ggml'];
$cpu = in_array('ggml-cpu:0', $devs) ? 'ggml-cpu:0' : end($devs);
$gpus = array_values(array_filter($devs, fn($d) => $d !== $cpu));
$d0 = $gpus[0] ?? $devs[0]; $d1 = $cpu; $d2 = $gpus[1] ?? $gpus[0] ?? $cpu;   /* three stages on stand-in devices (one may be used twice) */

$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
$b = $a;
for ($i = 0; $i < 3; $i++) $b = new Sigmoid(new Add(new MatMul($b, $m), 0.02));
$c = $b;
for ($i = 0; $i < 3; $i++) $c = new Exp(new Add(new MatMul($c, $m), -4.0));
$opts = ['async_min_ns' => 0];
$g = new Graph(['y' => $c]);
$plain = new Project(backend: 'ggml', options: $opts + ['device' => $cpu]);
$mk = fn() => new Project(backend: 'auto', options: $opts + ['devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1", 'exp' => "ggml:$d1"]]);
$two = $mk();
$rows = fn(int $b, int $k = 0) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $b * $n - 1)), [$b, $n]);
$host = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();
$want = fn(int $b, int $k = 0) => $host($plain->compute($g, ['x' => $rows($b, $k)])[0]);
$same = function ($got, $want) {   /* (the stages' products: ggml-cuda's Float32 products are TF32-class at precision medium) */
    if (count($got) !== count($want)) return 'rows ' . count($got) . ' != ' . count($want);
    $d = 0;
    foreach ($got as $i => $r) foreach ($r as $j => $v) $d = max($d, abs($v - $want[$i][$j]));
    return $d < 2e-3 ? 'same' : "differs by $d";
};
/* (add() starts a recipe's counters afresh: before its next run it has no pipeline yet) */
$stages = fn(Project $p) => $p->stats($g)['pipeline']['stages'] ?? [['passes' => 0, 'rows' => 0], ['passes' => 0, 'rows' => 0]];
$delta = function (Project $p, array $before) use ($g) {
    $out = [];
    foreach ($p->stats($g)['pipeline']['stages'] as $i => $s) $out[] = ($s['passes'] - $before[$i]['passes']) . '/' . ($s['rows'] - $before[$i]['rows']);
    return implode(' ', $out);
};

echo "== placement() of a symbolic batch reads the inputs' sizes\n";
$pl = $two->placement($g, ['x' => $rows(3)]);
echo count($pl['stages'] ?? []) >= 2 ? "two stages\n" : json_encode($pl) . "\n";

echo "== two stages, blocking: B=1, B=2, 16 rows\n";
foreach ([1, 2, 16] as $B) echo "B=$B ", $same($host($two->compute($g, ['x' => $rows($B, $B)])[0]), $want($B, $B)), "\n";
$st = $two->stats($g)['pipeline'];
echo count($st['stages']), " stages: ", implode(', ', array_map(fn($s) => $s['device'], $st['stages'])) === "$d0, $d1" ? 'on their devices' : json_encode($st), "\n";

echo "== 16 rows through limits 2 then 32: 8 passes, handed on pass by pass, one pass of 16 at the second stage\n";
$two->add($g, stages: [0 => ['max_batch' => 2], 1 => ['max_batch' => 32]]);
$s0 = $stages($two);
echo $same($host($two->compute($g, ['x' => $rows(16, 7)])[0]), $want(16, 7)), " (passes/rows per stage: ", $delta($two, $s0), ")\n";

echo "== unequal limits 2 and 4 (by device): B=1, B=2, and six concurrent calls\n";
$two = $mk();   // (a stage's setting cannot be cleared by add(): a project of its own for the limits by device)
$two->add($g, stages: [$d0 => ['max_batch' => 2], $d1 => ['max_batch' => 4]]);
foreach ([1, 2] as $B) echo "B=$B ", $same($host($two->compute($g, ['x' => $rows($B, 10 + $B)])[0]), $want($B, 10 + $B)), "\n";
[$res] = run_fibers(array_map(fn($k) => fn() => $host($two->compute($g, ['x' => $rows(1 + $k % 3, 20 + $k)])[0]), range(0, 5)));
$ok = 0;
foreach ($res as $k => $r) $ok += $same($r, $want(1 + $k % 3, 20 + $k)) === 'same';
echo "six calls: $ok of 6 the same\n";

echo "== two concurrent calls (16 rows, 3 rows) through limits 2 then 32: each its own rows, in order; the second stage merges them\n";
$two->add($g, stages: [$d0 => ['max_batch' => 2], $d1 => ['max_batch' => 32]]);
$s0 = $stages($two);
[$res] = run_fibers([fn() => $host($two->compute($g, ['x' => $rows(16, 30)])[0]), fn() => $host($two->compute($g, ['x' => $rows(3, 31)])[0])]);
echo "16 rows: ", $same($res[0], $want(16, 30)), "; 3 rows: ", $same($res[1], $want(3, 31)), "\n";
$s1 = $stages($two);
echo "first stage: ", $s1[0]['rows'] - $s0[0]['rows'], " rows in ", $s1[0]['passes'] - $s0[0]['passes'], " passes\n";
echo "second stage: ", $s1[1]['rows'] - $s0[1]['rows'], " rows, ", $s1[1]['passes'] - $s0[1]['passes'] <= 3 ? 'in at most 3 passes' : 'in ' . ($s1[1]['passes'] - $s0[1]['passes']) . ' passes', "\n";

echo "== first come, first served: three equal calls through limit 1 finish in their order\n";
$two->add($g, stages: [$d0 => ['max_batch' => 1], $d1 => ['max_batch' => 1]]);
[$res, $order] = run_fibers(array_map(fn($k) => fn() => $host($two->compute($g, ['x' => $rows(1, 40 + $k)])[0]), range(0, 2)));
echo json_encode($order), "\n";

echo "== many short calls of two fibers (a run's completion signals its caller after it is done: a caller woken before saw it running and waited for good)\n";
$two = $mk();
$one = $rows(1, 60);
$bad = 0;
for ($round = 0; $round < 1000; $round++) {
    [$res] = run_fibers([fn() => $two->compute($g, ['x' => $one])[0], fn() => $two->compute($g, ['x' => $one])[0]]);
    if ($round % 250 === 0) $bad += ($same($host($res[0]), $want(1, 60)) !== 'same') + ($same($host($res[1]), $want(1, 60)) !== 'same');
}
echo "1000 rounds, $bad wrong\n";

?>
--EXPECT--
== placement() of a symbolic batch reads the inputs' sizes
two stages
== two stages, blocking: B=1, B=2, 16 rows
B=1 same
B=2 same
B=16 same
2 stages: on their devices
== 16 rows through limits 2 then 32: 8 passes, handed on pass by pass, one pass of 16 at the second stage
same (passes/rows per stage: 8/16 1/16)
== unequal limits 2 and 4 (by device): B=1, B=2, and six concurrent calls
B=1 same
B=2 same
six calls: 6 of 6 the same
== two concurrent calls (16 rows, 3 rows) through limits 2 then 32: each its own rows, in order; the second stage merges them
16 rows: same; 3 rows: same
first stage: 19 rows in 10 passes
second stage: 19 rows, in at most 3 passes
== first come, first served: three equal calls through limit 1 finish in their order
[0,1,2]
== many short calls of two fibers (a run's completion signals its caller after it is done: a caller woken before saw it running and waited for good)
1000 rounds, 0 wrong
