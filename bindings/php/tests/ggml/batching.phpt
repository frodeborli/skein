--TEST--
ggml: dynamic batching (asynchronous runs on the plugin's worker): concurrent compute() calls of fibers on a graph with a batch axis run as one (each call's result equals its run alone); first come, first served in batches of max_batch rows; a graph whose rows are not independent is refused with the reason; deterministic runs coalesce too (the composition of a batch is an input) and repeat bit for bit; config() changes the limits from the next batch
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use function Skein\setup_async;
use Skein\{Add, MatMul, Sum, Tanh};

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
setup_async(fn($stream) => Fiber::suspend($stream));

$n = 384;   // (enough work per run that the calls overlap the run in flight)
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n * $n - 1)), [$n, $n]);
$big = $x;
for ($i = 0; $i < 24; $i++) $big = new Tanh(new Add(new MatMul($big, $m), 0.01));
$opts = ['async_min_ns' => 0, 'device' => Skein\backends()['ggml'][0]];
$g = new Graph(['y' => $big]);
$pg = new Project(backend: 'ggml', options: $opts);
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
$solo = [];
foreach (range(0, 7) as $k) $solo[$k] = $pg->compute($g, ['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize();   // alone (synchronous, outside fibers)

// (a) eight fibers, one row each: every result is the call's own, equal to its run alone
[$res] = run_fibers(array_map(fn($k) => fn() => $pg->compute($g, ['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 7)));
$same = true;
foreach ($res as $k => $v) foreach ($v[0] as $j => $y) if (abs($y - $solo[$k][0][$j]) > 1e-4) $same = false;
$st = $pg->stats($g)['batching'];
echo 'equal to the runs alone: ', $same ? 'yes' : 'no', '; coalesced: ', $st['coalesced_runs'] > 0 && $st['coalesced_calls'] > $st['coalesced_runs'] ? 'yes' : 'no', "\n";   // (how many calls wait depends on timing)

// (b) first come, first served, at most two rows a run: the calls that waited finish in the order they came (call 0 ran at once)
$p2 = new Project(backend: 'ggml', options: $opts, maxBatch: 2);
$p2->compute($g, ['x' => $row(0)]);
[$res, $order] = run_fibers(array_map(fn($k) => fn() => $p2->compute($g, ['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 6)));
$st = $p2->stats($g)['batching'];
$waited = array_values(array_filter($order, fn($k) => $k > 0));
$waited = array_merge(...array_map(function ($p) { sort($p); return $p; }, array_chunk($waited, 2)));   // (round 103: two calls of one run come back in either order)
echo 'order of the waiting calls: ', json_encode($waited), '; runs of at most 2 calls: ', $st['coalesced_runs'] >= 3 && $st['coalesced_calls'] <= 2 * $st['coalesced_runs'] ? 'yes' : json_encode($st), "\n";   // (round 103: how many runs depends on the gather rule's timing)

// (b2) add(): the recipe's settings, shared by every fiber; a change applies from the next batch (four rows a run now; add() starts the counters afresh)
$p2->add($g, maxBatch: 4);
$p2->compute($g, ['x' => $row(0)]);
run_fibers(array_map(fn($k) => fn() => $p2->compute($g, ['x' => $row($k)]), range(0, 6)));
$st = $p2->stats($g)['batching'];
echo 'after add(maxBatch: 4): runs ', $st['coalesced_runs'], ' for ', $st['coalesced_calls'], " calls\n";

// (c) at most six tokens a run (max_batch_tokens: the rows times their sequence length): calls of three tokens run two at a time; also as a setting of the project
$xs = new Input('xs', DType::Float32, ['batch', 'seq', $n]);
$bs = $xs;
for ($i = 0; $i < 24; $i++) $bs = new Tanh(new Add(new MatMul($bs, $m), 0.01));
$seq = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, 3 * $n - 1)), [1, 3, $n]);
$gs = new Graph(['y' => $bs]);
$p3b = new Project(backend: 'ggml', options: $opts);
$p3b->add($gs, maxBatchTokens: 6);
foreach ([new Project(backend: 'ggml', options: $opts, maxBatchTokens: 6), $p3b] as $p3) {
    $p3->compute($gs, ['xs' => $seq(0)]);
    run_fibers(array_map(fn($k) => fn() => $p3->compute($gs, ['xs' => $seq($k)]), range(0, 6)));
    $st = $p3->stats($gs)['batching'];
    echo 'six tokens a run: runs ', $st['coalesced_runs'], ' for ', $st['coalesced_calls'], " calls\n";
}

// (d) rows that are not independent: refused, with the reason
$h = new Graph(['s' => new Sum(new MatMul($x, $m), axis: 0)]);
echo json_encode($pg->stats($h)['batching']), "\n";

// (f) deterministic runs (round 99, the 2026-11-23 rule: the composition of a batch is an input): they coalesce too, and two identical batched
// rounds (the same calls, in pairs: max_batch 2, as in (b)) give identical bits
$pa = new Project(backend: 'ggml', options: $opts, deterministic: true, maxBatch: 2);
$pa->compute($g, ['x' => $row(0)]);
$round = fn() => run_fibers(array_map(fn($k) => fn() => $pa->compute($g, ['x' => $row($k)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize(), range(0, 6)))[0];
$r1 = $round();
$r2 = $round();
$st = $pa->stats($g)['batching'];
/* The pairs: calls - runs, the calls that ran with another (six). The runs of one call: at most one, the second round's first call. Since round
 * 104 a call on one device queues while the callers of earlier passes are expected back (within their measured turnaround and four times its
 * deviation and a millisecond, then they are given up). The second round starts right after the first, whose callers (fibers that ended)
 * cannot be told from callers that come back, so its first call waits that window and runs alone: 7 runs for 13 calls, on every run here
 * (6 for 12 before round 104). Only timing makes it 6 for 12 (a pause between the rounds longer than the window), so the exact count is not
 * asserted. More than one run of one call would be calls queued for callers long gone; batch_lone_call.phpt guards that exactly */
echo 'deterministic: two batched rounds identical ', $r1 === $r2 ? 'yes' : 'no', ', calls that ran with another ', $st['coalesced_calls'] - $st['coalesced_runs'],
    ', runs of one call ', in_array($st['coalesced_runs'] - 6, [0, 1], true) && $st['coalesced_calls'] - $st['coalesced_runs'] === 6 ? 'at most one' : json_encode($st), "\n";

// (g) regression (round 60): two recipes in one project, its turns taken by leases. A call that waited for the next batch of g got a run that then
// waited for its turn (the other fiber's run of g2 went first); nobody polled that run, and the fibers waited for ever (two fibers generating
// with Stable Diffusion's graphs)
$g2 = new Graph(['y' => new Tanh(new Add(new MatMul($big, $m), 0.5))]);
$pt = new Project(backend: 'ggml', options: $opts, leaseTimeout: 20);
$pt->compute($g, ['x' => $row(0)]); $pt->compute($g2, ['x' => $row(0)]);
[$res] = run_fibers([fn() => [$pt->compute($g, ['x' => $row(1)]), $pt->compute($g2, ['x' => $row(1)]), $pt->compute($g2, ['x' => $row(2)])],
    fn() => [$pt->compute($g, ['x' => $row(3)]), $pt->compute($g2, ['x' => $row(3)])]]);
echo 'two recipes, two fibers: ', count($res[0]), ' and ', count($res[1]), " runs\n";
?>
--EXPECT--
equal to the runs alone: yes; coalesced: yes
order of the waiting calls: [1,2,3,4,5,6]; runs of at most 2 calls: yes
after add(maxBatch: 4): runs 2 for 6 calls
six tokens a run: runs 3 for 6 calls
six tokens a run: runs 3 for 6 calls
{"enabled":false,"reason":"a reduction over the batch axis","coalesced_runs":0,"coalesced_calls":0,"passes":0,"rows":0}
deterministic: two batched rounds identical yes, calls that ran with another 6, runs of one call at most one
two recipes, two fibers: 3 and 2 runs
