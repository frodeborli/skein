--TEST--
ggml: dynamic batching (asynchronous runs on the plugin's worker): concurrent compute() calls of fibers on a graph with a batch axis run as one (each call's result equals its run alone); first come, first served in batches of max_batch rows; a graph whose rows are not independent is refused with the reason; deterministic runs do not coalesce; config() changes the limits from the next batch
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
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
$opts = ['async_min_ns' => 0, 'device' => Skein\backends()['ggml'][0]];
$g = (new Graph(['y' => $big]))->withBackend('ggml', $opts);
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
$solo = [];
foreach (range(0, 7) as $k) $solo[$k] = $g->compute(['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize();   // alone (synchronous, outside fibers)

// (a) eight fibers, one row each: every result is the call's own, equal to its run alone
[$res] = run_fibers(array_map(fn($k) => fn() => $g->compute(['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 7)));
$same = true;
foreach ($res as $k => $v) foreach ($v[0] as $j => $y) if (abs($y - $solo[$k][0][$j]) > 1e-4) $same = false;
$st = $g->stats()['batching'];
echo 'equal to the runs alone: ', $same ? 'yes' : 'no', '; coalesced: ', $st['coalesced_runs'] > 0 && $st['coalesced_calls'] > $st['coalesced_runs'] ? 'yes' : 'no', "\n";   // (how many calls wait depends on timing)

// (b) first come, first served, at most two rows a run: the calls that waited finish in the order they came (call 0 ran at once)
$g2 = (new Graph(['y' => $big]))->withBackend('ggml', $opts + ['max_batch' => 2]);
$g2->compute(['x' => $row(0)]);
[$res, $order] = run_fibers(array_map(fn($k) => fn() => $g2->compute(['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 6)));
$st = $g2->stats()['batching'];
echo 'order of the waiting calls: ', json_encode(array_values(array_filter($order, fn($k) => $k > 0))), '; runs ', $st['coalesced_runs'], ' for ', $st['coalesced_calls'], " calls\n";

// (b2) config(): the graph's settings, shared by every fiber; a change applies from the next batch (four rows a run now)
$before = $g2->stats()['batching'];
$g2->config(['max_batch' => 4]);
$g2->compute(['x' => $row(0)]);
run_fibers(array_map(fn($k) => fn() => $g2->compute(['x' => $row($k)]), range(0, 6)));
$st = $g2->stats()['batching'];
echo 'after config(max_batch 4): runs ', $st['coalesced_runs'] - $before['coalesced_runs'], ' for ', $st['coalesced_calls'] - $before['coalesced_calls'], " calls\n";

// (c) at most six tokens a run (max_batch_tokens: the rows times their sequence length): calls of three tokens run two at a time; also through a Context
$xs = new Input('xs', DType::Float32, ['batch', 'seq', $n]);
$bs = $xs;
for ($i = 0; $i < 24; $i++) $bs = tanh(add(matmul($bs, $m), 0.01));
$seq = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, 3 * $n - 1)), [1, 3, $n]);
foreach ([(new Graph(['y' => $bs]))->withBackend('ggml', $opts + ['max_batch_tokens' => 6]), (new Graph(['y' => $bs]))->withBackend('ggml', $opts)->withContext(new Skein\Context()->withBatching(maxBatchTokens: 6))] as $g3) {
    $g3->compute(['xs' => $seq(0)]);
    run_fibers(array_map(fn($k) => fn() => $g3->compute(['xs' => $seq($k)]), range(0, 6)));
    $st = $g3->stats()['batching'];
    echo 'six tokens a run: runs ', $st['coalesced_runs'], ' for ', $st['coalesced_calls'], " calls\n";
}

// (d) rows that are not independent: refused, with the reason
$h = (new Graph(['s' => sum(matmul($x, $m), axis: 0)]))->withBackend('ggml', $opts);
echo json_encode($h->stats()['batching']), "\n";

// (f) deterministic runs (what priority 'accurate' implies; ggml-cuda has no 'highest' products): no coalescing (a row's numerics would depend on the rows it ran with)
$ga = (new Graph(['y' => $big]))->withBackend('ggml', $opts + ['deterministic' => true]);
$ga->compute(['x' => $row(0)]);
[$res] = run_fibers(array_map(fn($k) => fn() => $ga->compute(['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 7)));
$same = true;
foreach ($res as $k => $v) foreach ($v[0] as $j => $y) if ($y !== $ga->compute(['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize()[0][$j]) $same = false;
$st = $ga->stats()['batching'];
echo 'accurate: identical ', $same ? 'yes' : 'no', ', coalesced runs ', $st['coalesced_runs'], "\n";
?>
--EXPECT--
equal to the runs alone: yes; coalesced: yes
order of the waiting calls: [1,2,3,4,5,6]; runs 3 for 6 calls
after config(max_batch 4): runs 2 for 6 calls
six tokens a run: runs 3 for 6 calls
six tokens a run: runs 3 for 6 calls
{"enabled":false,"reason":"a reduction over the batch axis","coalesced_runs":0,"coalesced_calls":0,"passes":0,"rows":0}
accurate: identical yes, coalesced runs 0
