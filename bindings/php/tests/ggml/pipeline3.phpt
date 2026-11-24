--TEST--
ggml: a pipeline of three stages on three devices with limits 16, 2, 32: the third stage holds a 16-row call until all its rows have arrived and runs it as one pass (the second stage runs 8); a call queued behind it is not held up: the queues are first come, first served, so its rows reach the third stage after the last rows of the first; each result equals the graph on one device
--SKIPIF--
<?php if (!extension_loaded('skein') || count(array_unique(Skein\backends()['ggml'] ?? [])) < 3) die('skip needs the ggml plugin with three devices'); ?>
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
$two = new Project(backend: 'auto', options: $opts + ['devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1", 'exp' => "ggml:$d1"]]);
$three = new Project(backend: 'auto', options: $opts + ['devices' => ["ggml:$d0", "ggml:$d1", "ggml:$d2"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1", 'exp' => "ggml:$d2"]]);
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
$stages = fn(Project $p) => $p->stats($g)['pipeline']['stages'] ?? [['passes' => 0, 'rows' => 0], ['passes' => 0, 'rows' => 0], ['passes' => 0, 'rows' => 0]];
$delta = function (Project $p, array $before) use ($g) {
    $out = [];
    foreach ($p->stats($g)['pipeline']['stages'] as $i => $s) $out[] = ($s['passes'] - $before[$i]['passes']) . '/' . ($s['rows'] - $before[$i]['rows']);
    return implode(' ', $out);
};

echo "== three stages, limits 16, 2, 32: the third stage holds a 16-row call until it has arrived (one pass of 16); a call behind it is not held up (the queues are first come, first served: it reaches the third stage after the last rows of the first)\n";
$three->add($g, stages: [0 => ['max_batch' => 16], 1 => ['max_batch' => 2], 2 => ['max_batch' => 32]]);
echo "B=1 ", $same($host($three->compute($g, ['x' => $rows(1, 50)])[0]), $want(1, 50)), "\n";
$s0 = $stages($three);
echo "16 rows: ", $same($host($three->compute($g, ['x' => $rows(16, 51)])[0]), $want(16, 51)), " (passes/rows per stage: ", $delta($three, $s0), ")\n";
$s0 = $stages($three);
[$res, $order] = run_fibers([fn() => $host($three->compute($g, ['x' => $rows(16, 52)])[0]), fn() => $host($three->compute($g, ['x' => $rows(1, 53)])[0])]);
echo "16 rows: ", $same($res[0], $want(16, 52)), "; 1 row: ", $same($res[1], $want(1, 53)), "; finished: ", json_encode($order), "\n";
$s1 = $stages($three);
echo "third stage: ", $s1[2]['passes'] - $s0[2]['passes'], " passes of ", $s1[2]['rows'] - $s0[2]['rows'], " rows\n";
?>
--EXPECT--
== three stages, limits 16, 2, 32: the third stage holds a 16-row call until it has arrived (one pass of 16); a call behind it is not held up (the queues are first come, first served: it reaches the third stage after the last rows of the first)
B=1 same
16 rows: same (passes/rows per stage: 1/16 8/16 1/16)
16 rows: same; 1 row: same; finished: [0,1]
third stage: 2 passes of 17 rows
