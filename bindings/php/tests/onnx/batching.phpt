--TEST--
Dynamic batching: concurrent compute() calls of fibers on a graph with a batch axis run as one (each call's result equals its run alone); first come, first served in batches of max_batch rows; a call of more rows runs in parts (4 then 3) and gets one result; a graph whose rows are not independent is refused with the reason; priority 'accurate' does not coalesce
--SKIPIF--
<?php if (!extension_loaded('skein') || !\Skein\onnx\available()) die('skip ONNX Runtime not available (set SKEIN_ONNXRUNTIME_LIBRARY)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{add, matmul, tanh, sum, set_waiter};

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
        if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
        ksort($r);
        foreach ($r as $k => $_) {
            $s = $fibers[$k]->resume();
            if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); $order[] = $k; unset($fibers[$k], $streams[$k]); } else $streams[$k] = $s;
        }
    }
    ksort($results);
    return [$results, $order];
}
set_waiter(fn($stream) => Fiber::suspend($stream));

$n = 384;   // (enough work per run that the calls overlap the run in flight)
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n * $n - 1)), [$n, $n]);
$big = $x;
for ($i = 0; $i < 24; $i++) $big = tanh(add(matmul($big, $m), 0.01));
$opts = ['async_min_ns' => 0, 'providers' => ['cpu'], 'threads' => 1];
$g = (new Graph(['y' => $big]))->withBackend('onnxruntime', $opts);
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
$solo = [];
foreach (range(0, 7) as $k) $solo[$k] = $g->compute(['x' => $row($k)])[0]->jsonSerialize();   // alone (synchronous, outside fibers)

// (a) eight fibers, one row each: every result is the call's own, equal to its run alone
[$res] = run_fibers(array_map(fn($k) => fn() => $g->compute(['x' => $row($k)])[0]->jsonSerialize(), range(0, 7)));
$same = true;
foreach ($res as $k => $v) foreach ($v[0] as $j => $y) if (abs($y - $solo[$k][0][$j]) > 1e-6) $same = false;
$st = $g->stats()['batching'];
echo 'equal to the runs alone: ', $same ? 'yes' : 'no', '; coalesced: ', $st['coalesced_runs'] > 0 && $st['coalesced_calls'] > $st['coalesced_runs'] ? 'yes' : 'no', "\n";   // (how many calls wait depends on timing)

// (b) first come, first served, at most two rows a run: the calls that waited finish in the order they came (call 0 ran at once)
$g2 = (new Graph(['y' => $big]))->withBackend('onnxruntime', $opts + ['max_batch' => 2]);
$g2->compute(['x' => $row(0)]);
[$res, $order] = run_fibers(array_map(fn($k) => fn() => $g2->compute(['x' => $row($k)])[0]->jsonSerialize(), range(0, 6)));
$st = $g2->stats()['batching'];
echo 'order of the waiting calls: ', json_encode(array_values(array_filter($order, fn($k) => $k > 0))), '; runs ', $st['coalesced_runs'], ' for ', $st['coalesced_calls'], " calls\n";

// (c) a call of more rows than max_batch: run in parts of max_batch rows, one after another, the caller sees one result (blocking, and in a fiber)
$g4 = (new Graph(['y' => $big]))->withBackend('onnxruntime', $opts + ['max_batch' => 4]);
$seven = F(array_merge(...array_map(fn($k) => $row($k)->jsonSerialize()[0], range(0, 6))), [7, $n]);
$y = $g4->compute(['x' => $seven])[0]->jsonSerialize();
[$res] = run_fibers([fn() => $g4->compute(['x' => $seven])[0]->jsonSerialize()]);
$same = count($y) === 7 && $res[0] == $y;
foreach (range(0, 6) as $k) foreach ($y[$k] as $j => $v) if (abs($v - $solo[$k][0][$j]) > 1e-6) $same = false;
$st = $g4->stats()['batching'];
echo 'seven rows at max_batch 4: equal to the rows alone ', $same ? 'yes' : 'no', ', ', $st['passes'], ' passes of ', $st['rows'], " rows\n";

// (d) rows that are not independent: refused, with the reason
$h = (new Graph(['s' => sum(matmul($x, $m), axis: 0)]))->withBackend('onnxruntime', $opts);
echo json_encode($h->stats()['batching']), "\n";

// (f) priority 'accurate': no coalescing (a row's numerics would depend on the rows it ran with)
$ga = (new Graph(['y' => $big]))->withBackend('onnxruntime', $opts + ['priority' => 'accurate']);
$ga->compute(['x' => $row(0)]);
[$res] = run_fibers(array_map(fn($k) => fn() => $ga->compute(['x' => $row($k)])[0]->jsonSerialize(), range(0, 7)));
$same = true;
foreach ($res as $k => $v) foreach ($v[0] as $j => $y) if ($y !== $ga->compute(['x' => $row($k)])[0]->jsonSerialize()[0][$j]) $same = false;
$st = $ga->stats()['batching'];
echo 'accurate: identical ', $same ? 'yes' : 'no', ', coalesced runs ', $st['coalesced_runs'], "\n";
?>
--EXPECT--
equal to the runs alone: yes; coalesced: yes
order of the waiting calls: [1,2,3,4,5,6]; runs 3 for 6 calls
seven rows at max_batch 4: equal to the rows alone yes, 4 passes of 14 rows
{"enabled":false,"reason":"a reduction over the batch axis","coalesced_runs":0,"coalesced_calls":0,"passes":0,"rows":0}
accurate: identical yes, coalesced runs 0
