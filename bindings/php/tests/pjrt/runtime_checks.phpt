--TEST--
pjrt: errors that only the values of a run reveal (take() and scatter_add() of an index out of range, update_slice() at a start where the region does not fit, an integer to a negative power) fail the run as on the reference backend, also inside a Scan, a WhileLoop body and the branch of a Cond that runs (regression: XLA clamped the index or the start and returned a wrong result). A WhileLoop predicate that needs such a check is refused with the reason. Donation (computeInto in place) and asynchronous runs report the error too, and a failed run writes no destination of computeInto (regression, round 40: a donated destination took the failed run's values).
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input};
use function Skein\setup_async;
use Skein\{Add, Cast, Cond, Less, Pow, Reshape, Scan, ScatterAdd, Sum, Take, UpdateSlice, WhileLoop};

function T(DType $dt, array $shape, array $v) { return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [count($v)])->convert($dt)->buffer->view($dt, $shape); }
function flat($t) { return array_values(unpack('e*', $t->to(CpuDevice::get())->convert(DType::Float64)->buffer->toString() ?: '')); }
function run(Graph $g, string $b, array $in) {
    try { $pb = new Skein\Project(backend: $b); $r = array_map('flat', $pb->compute($g, array_intersect_key($in, $g->inputs)));
        return [$r, implode(',', array_unique(array_map(fn($p) => (string)$p['backend'], $pb->stats($g)['plans'])))]; }
    catch (Throwable $e) { return [get_class($e) . ': ' . $e->getMessage(), '']; }
}

$t = new Input('t', DType::Float32, [5]); $i = new Input('i', DType::Int64, [2]); $p = new Input('p', DType::Int64, []);
$tv = T(DType::Float32, [5], [10, 11, 12, 13, 14]);
/* the body of the loops: h + t[ip] (ip a row of i) */
$row = fn($x, $j) => new Reshape(new Take($x, new Reshape($j, [1])), []);
$cases = [
    'take' => [new Take($t, $i)],
    'scatter_add' => [new ScatterAdd($t, $i, T(DType::Float32, [2], [1, 2]))],
    'update_slice' => [new UpdateSlice($t, T(DType::Float32, [2], [7, 8]), [$p])],
    'pow' => [new Pow(new Cast($t, DType::Int32), new Cast($p, DType::Int32))],
    'scan' => array_values((new Scan(fn($c, $rw) => [['h' => new Add($c['h'], $row($t, $rw($i)))], []], ['h' => T(DType::Float32, [], [0])], 2))->carries),
    'while' => array_values((new WhileLoop(fn($c) => new Less($c['k'], 2), fn($c) => ['k' => new Add($c['k'], 1), 'acc' => new Add($c['acc'], $row($t, $row($i, $c['k'])))], ['k' => T(DType::Int64, [], [0]), 'acc' => T(DType::Float32, [], [0])]))->carries),
    'cond (the branch that runs)' => [new Cond(new Less($p, 3), fn($o) => new Sum(new Take($o['P'], $o['I'])), fn($o) => new Sum($o['P']), ['P' => $t, 'I' => $i])],
];
$ins = ['in range' => ['t' => $tv, 'i' => T(DType::Int64, [2], [4, -5]), 'p' => T(DType::Int64, [], [2])],
        'out of range' => ['t' => $tv, 'i' => T(DType::Int64, [2], [1, 5]), 'p' => T(DType::Int64, [], [-1])]];
foreach ($cases as $name => $outs) {
    $g = new Graph($outs);
    foreach ($ins as $what => $in) {
        [$want] = run($g, 'reference', $in); [$got, $on] = run($g, 'pjrt', $in);
        $same = is_array($want) ? ($got === $want ? 'as the reference' : 'differs: ' . json_encode($got)) : (is_string($got) && explode(':', $got)[0] === explode(':', $want)[0] ? "fails: $got" : 'differs: ' . json_encode($got) . " (reference: $want)");
        printf("%s, %s: %s%s\n", $name, $what, $same, $on && $on !== 'pjrt' ? " (ran on $on)" : '');
    }
}
/* a branch that does not run is not checked (the take reads the branch's parameters: it is not computed before the cond) */
$g = new Graph([new Cond(new Less($p, 3), fn($o) => new Sum($o['P']), fn($o) => new Sum(new Take($o['P'], $o['I'])), ['P' => $t, 'I' => $i])]);
[$want] = run($g, 'reference', $ins['out of range']); [$got] = run($g, 'pjrt', $ins['out of range']);
echo 'cond (the branch that does not run), out of range: ', $got === $want ? 'as the reference' : 'differs: ' . json_encode($got) . ' (reference: ' . json_encode($want) . ')', "\n";
/* a loop's predicate cannot report a check */
[$got] = run(new Graph(array_values((new WhileLoop(fn($c) => new Less($row($t, $c['k']), 12), fn($c) => ['k' => new Add($c['k'], 1)], ['k' => T(DType::Int64, [], [0])]))->carries)), 'pjrt', ['t' => $tv]);
echo 'while (a predicate that takes): ', $got, "\n";

/* computeInto: a run whose check fails writes no destination (regression, round 40: a donated destination took the failed run's values).
 * In place (the destination is the input: its buffer is donated), into another device tensor, into a host tensor; the KV cache pattern
 * (update_slice at a position that is an input, in place) too. The destinations hold a sentinel (-1) before. */
$dev = new Skein\pjrt\Device(Skein\backends()['pjrt'][0]);
$s = new Input('s', DType::Float32, [5]); $q = new Input('q', DType::Int64, []);
$sent = fn() => T(DType::Float32, [5], [-1, -1, -1, -1, -1]);
$u = new Graph(['s' => new ScatterAdd($s, $i, T(DType::Float32, [2], [1, 1]))]);
$kv = new Graph(['s' => new UpdateSlice($s, T(DType::Float32, [2], [7, 8]), [$q])]);
$pp = new Skein\Project(backend: 'pjrt');
foreach (['in place' => [$u, true, 'i', [0, 7], [0, 0]], 'into a device tensor' => [$u, false, 'i', [0, 7], [0, 0]], 'into a host tensor' => [$u, null, 'i', [0, 7], [0, 0]],
          'update_slice in place' => [$kv, true, 'q', [4], [3]]] as $what => [$g, $mode, $ix, $bad, $good]) {
    $dst = $mode === null ? $sent() : $sent()->to($dev);
    $src = $mode ? $dst : $sent()->to($dev);
    $mk = fn($v) => count($v) > 1 ? T(DType::Int64, [2], $v) : T(DType::Int64, [], $v);
    try { $pp->computeInto($g, ['s' => $dst], ['s' => $src, $ix => $mk($bad)]); $r = 'no error'; } catch (Throwable $e) { $r = get_class($e) . ': ' . $e->getMessage(); }
    echo "computeInto $what, a failing check: $r; the destination: ", json_encode(flat($dst)), "\n";
    $pp->computeInto($g, ['s' => $dst], ['s' => $src, $ix => $mk($good)]);
    echo "computeInto $what, then in range: ", json_encode(flat($dst)), "\n";
}
foreach (['scatter_add' => $u, 'update_slice' => $kv] as $n => $g) echo "$n in place donated: ", max(array_map(fn($p) => $p['backend_info']['donation_variants'], $pp->stats($g)['plans'])) > 0 ? 'yes' : 'no', "\n";

/* a partitioned plan (the option mesh: pj_run_spmd; one device here) */
$m = new Graph([new Take($t, $i)]);
$pm = new Skein\Project(backend: 'pjrt', options: ['mesh' => '1']);
foreach ($ins as $what => $in) { try { $r = json_encode(flat($pm->compute($m, ['t' => $tv, 'i' => $in['i']])[0])); } catch (Throwable $e) { $r = get_class($e) . ': ' . $e->getMessage(); } echo "partitioned, $what: $r\n"; }

/* asynchronously (setup_async(), a Fiber): the run is made again synchronously and fails with the message */
$a = new Graph([new Take($t, $i)]);
$pa = new Skein\Project(backend: 'pjrt', options: ['async_min_ns' => 0]);
$pa->compute($a, ['t' => $tv, 'i' => $ins['in range']['i']]);
$calls = 0;
setup_async(function ($stream) use (&$calls) { $calls++; $r = [$stream]; $w = $e = null; stream_select($r, $w, $e, 5); });
$f = new Fiber(function () use ($pa, $a, $ins, $tv) { try { $pa->compute($a, ['t' => $tv, 'i' => $ins['out of range']['i']]); return 'no error'; } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } });
$f->start();
echo 'asynchronously, out of range: ', $f->getReturn(), '; the waiter was called: ', $calls > 0 ? 'yes' : 'no', "\n";
\Skein\reset_async();
?>
--EXPECT--
take, in range: as the reference
take, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
scatter_add, in range: as the reference
scatter_add, out of range: fails: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5
update_slice, in range: as the reference
update_slice, out of range: fails: ValueError: update_slice(): the region of length 2 does not fit axis 0 (length 5) at its start
pow, in range: as the reference
pow, out of range: fails: ValueError: Negative exponent in an integer power; convert() to a float dtype first
scan, in range: as the reference
scan, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
while, in range: as the reference
while, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
cond (the branch that runs), in range: as the reference
cond (the branch that runs), out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
cond (the branch that does not run), out of range: as the reference
while (a predicate that takes): ValueError: pjrt: cannot translate this graph: while_loop: its predicate computes something that is checked at run time (take(): an index is out of bounds for axis 0 with size 5): a cond region has no results to report it
computeInto in place, a failing check: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5; the destination: [-1,-1,-1,-1,-1]
computeInto in place, then in range: [1,-1,-1,-1,-1]
computeInto into a device tensor, a failing check: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5; the destination: [-1,-1,-1,-1,-1]
computeInto into a device tensor, then in range: [1,-1,-1,-1,-1]
computeInto into a host tensor, a failing check: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5; the destination: [-1,-1,-1,-1,-1]
computeInto into a host tensor, then in range: [1,-1,-1,-1,-1]
computeInto update_slice in place, a failing check: ValueError: update_slice(): the region of length 2 does not fit axis 0 (length 5) at its start; the destination: [-1,-1,-1,-1,-1]
computeInto update_slice in place, then in range: [-1,-1,-1,7,8]
scatter_add in place donated: yes
update_slice in place donated: yes
partitioned, in range: [14,10]
partitioned, out of range: ValueError: take(): an index is out of bounds for axis 0 with size 5
asynchronously, out of range: ValueError: take(): an index is out of bounds for axis 0 with size 5; the waiter was called: yes
