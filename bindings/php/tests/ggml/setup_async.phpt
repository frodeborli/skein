--TEST--
ggml (round 97): Skein\setup_async(). Eight fibers each compute() one row of a batched graph on an idle device: with a gather closure the first call holds the device while its closure runs (once), the other seven queue behind it and the eight run as one (one coalesced run of eight calls), each result its run alone; without one, the first call starts at once and the others coalesce after it. \Skein\reset_async() removes the setup (setup_async() takes closures only); a throwing gather closure lets the queued calls go; set_waiter() is deprecated
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, MatMul, Tanh};

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

/** a scheduler: a fiber suspends with a stream (waiting for a job) or with 'gather' (its gather closure: resumed once every fiber has started) */
function run_fibers(array $fns): array
{
    $fibers = $streams = $later = $results = $errors = [];
    $step = function ($k, $v) use (&$fibers, &$streams, &$later, &$results) {
        if ($fibers[$k]->isTerminated()) { $results[$k] = $fibers[$k]->getReturn(); unset($fibers[$k], $streams[$k]); return; }
        if ($v === 'gather') $later[] = $k; else $streams[$k] = $v;
    };
    foreach ($fns as $k => $fn) { $fibers[$k] = new Fiber($fn); $step($k, $fibers[$k]->start()); }
    while ($fibers) {
        foreach ($later as $i => $k) { unset($later[$i]); $step($k, $fibers[$k]->resume()); }
        if (!$streams) continue;
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 10)) throw new Exception('timeout');
        foreach ($r as $k => $_) { unset($streams[$k]); $step($k, $fibers[$k]->resume()); }
    }
    ksort($results);
    return $results;
}

$n = 256;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 16, range(0, $n * $n - 1)), [$n, $n]);
$y = $x;
for ($i = 0; $i < 8; $i++) $y = new Tanh(new Add(new MatMul($y, $m), 0.01));
$g = new Graph(['y' => $y]);
$row = fn(int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $n - 1)), [1, $n]);
$opts = ['async_min_ns' => 0, 'device' => Skein\backends()['ggml'][0]];
$read = fn($t) => $t->to(\Buffers\CpuDevice::get())->jsonSerialize();

foreach (['with a gather closure' => true, 'without' => false] as $what => $gather) {
    $p = new Project(backend: 'ggml', options: $opts, maxBatch: 8);
    $solo = [];
    foreach (range(0, 7) as $k) $solo[$k] = $read($p->compute($g, ['x' => $row($k)])[0]);   // (outside fibers: alone, synchronously)
    $gathers = 0;
    Skein\setup_async(fn($s) => Fiber::suspend($s), $gather ? function () use (&$gathers) { $gathers++; Fiber::suspend('gather'); } : null);
    $before = $p->stats($g)['batching'];
    $res = run_fibers(array_map(fn($k) => fn() => $read($p->compute($g, ['x' => $row($k)])[0]), range(0, 7)));
    Skein\reset_async();
    $st = $p->stats($g)['batching'];
    $same = true;
    foreach ($res as $k => $v) foreach ($v[0] as $j => $yv) if (abs($yv - $solo[$k][0][$j]) > 1e-4) $same = false;
    printf("%s: gather closure called %d time(s); %d coalesced run(s) of %d calls; results as alone: %s\n", $what, $gathers,
        $st['coalesced_runs'] - $before['coalesced_runs'], $st['coalesced_calls'] - $before['coalesced_calls'], $same ? 'yes' : 'no');
}

// a throwing gather closure: its call fails, the call queued behind it still runs. (compiler 4, item ii) The shape is run once first, outside fibers:
// a fiber's call of a shape not compiled yet is handed to the compile thread and runs alone once its plan is made, with no gather
$p = new Project(backend: 'ggml', options: $opts, maxBatch: 8);
$p->compute($g, ['x' => $row(0)]);
Skein\setup_async(fn($s) => Fiber::suspend($s), function () { Fiber::suspend('gather'); throw new RuntimeException('gather failed'); });
$res = run_fibers([
    function () use ($p, $g, $row, $read) { try { $p->compute($g, ['x' => $row(0)]); return 'ran'; } catch (RuntimeException $e) { return $e->getMessage(); } },
    fn() => count($read($p->compute($g, ['x' => $row(1)])[0])[0]) === $n ? 'ran' : 'wrong',
]);
Skein\reset_async();
echo "throwing gather: ", implode(', ', $res), "\n";
echo "waiter after reset_async(): ", var_export(Skein\waiter(), true), "\n";
try { Skein\setup_async(null); } catch (TypeError $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
Skein\set_waiter(fn($s) => Fiber::suspend($s));
echo "set_waiter still sets the waiter: ", Skein\waiter() !== null ? 'yes' : 'no', "\n";
Skein\reset_async();
?>
--EXPECTF--
with a gather closure: gather closure called 1 time(s); 1 coalesced run(s) of 8 calls; results as alone: yes
without: gather closure called 0 time(s); %d coalesced run(s) of 7 calls; results as alone: yes
throwing gather: gather failed, ran
waiter after reset_async(): NULL
TypeError: Skein\setup_async(): Argument #1 ($readableSuspendFn) must be of type Closure, null given

Deprecated: Function Skein\set_waiter() is deprecated in %s on line %d
set_waiter still sets the waiter: yes
