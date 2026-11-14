--TEST--
pjrt: errors that only the values of a run reveal (take() and scatter_add() of an index out of range, update_slice() at a start where the region does not fit, an integer to a negative power) fail the run as on the reference backend, also inside a scan_loop(), a while_loop_op() body and the branch of a cond_op() that runs (regression: XLA clamped the index or the start and returned a wrong result). A while_loop_op() predicate that needs such a check is refused with the reason. Donation (computeInto in place) and asynchronous runs report the error too.
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input};
use function Skein\{take, scatter_add, update_slice, pow, sum, reshape, scan_loop, while_loop_op, cond_op, less, add, cast, set_waiter};

function T(DType $dt, array $shape, array $v) { return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [count($v)])->convert($dt)->buffer->view($dt, $shape); }
function flat($t) { return array_values(unpack('e*', $t->to(CpuDevice::get())->convert(DType::Float64)->buffer->toString() ?: '')); }
function run(Graph $g, string $b, array $in) {
    try { $gb = $g->withBackend($b); $r = array_map('flat', $gb->compute(array_intersect_key($in, $g->inputs)));
        return [$r, implode(',', array_unique(array_map(fn($p) => (string)$p['backend'], $gb->stats()['plans'])))]; }
    catch (Throwable $e) { return [get_class($e) . ': ' . $e->getMessage(), '']; }
}

$t = new Input('t', DType::Float32, [5]); $i = new Input('i', DType::Int64, [2]); $p = new Input('p', DType::Int64, []);
$tv = T(DType::Float32, [5], [10, 11, 12, 13, 14]);
/* the body of the loops: h + t[ip] (ip a row of i) */
$h = new Input('h', DType::Float32, []); $ip = new Input('ip', DType::Int64, []);
$k = new Input('k', DType::Int64, []); $acc = new Input('acc', DType::Float32, []);
$P = new Input('P', DType::Float32, [5]); $I = new Input('I', DType::Int64, [2]);   /* (the parameters of a branch) */
$row = fn($x, $j) => reshape(take($x, reshape($j, [1])), []);
$cases = [
    'take' => [take($t, $i)],
    'scatter_add' => [scatter_add($t, $i, T(DType::Float32, [2], [1, 2]))],
    'update_slice' => [update_slice($t, T(DType::Float32, [2], [7, 8]), [$p])],
    'pow' => [pow(cast($t, DType::Int32), cast($p, DType::Int32))],
    'scan' => scan_loop([add($h, $row($t, $ip))], [$h], [$ip], [T(DType::Float32, [], [0])], [$i], 2),
    'while' => while_loop_op(less($k, 2), [add($k, 1), add($acc, $row($t, $row($i, $k)))], [$k, $acc], [T(DType::Int64, [], [0]), T(DType::Float32, [], [0])]),
    'cond (the branch that runs)' => cond_op(less($p, 3), [sum(take($P, $I))], [sum($P)], [$P, $I], [$t, $i]),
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
$g = new Graph(cond_op(less($p, 3), [sum($P)], [sum(take($P, $I))], [$P, $I], [$t, $i]));
[$want] = run($g, 'reference', $ins['out of range']); [$got] = run($g, 'pjrt', $ins['out of range']);
echo 'cond (the branch that does not run), out of range: ', $got === $want ? 'as the reference' : 'differs: ' . json_encode($got) . ' (reference: ' . json_encode($want) . ')', "\n";
/* a loop's predicate cannot report a check */
[$got] = run(new Graph(while_loop_op(less($row($t, $k), 12), [add($k, 1)], [$k], [T(DType::Int64, [], [0])])), 'pjrt', ['t' => $tv]);
echo 'while (a predicate that takes): ', $got, "\n";

/* computeInto in place (the destination's buffer is donated): the run fails, and the destination is still a valid tensor */
$s = new Input('s', DType::Float32, [5]);
$st = $tv->to(new Skein\pjrt\Device(Skein\backends()['pjrt'][0]));
$u = (new Graph(['s' => scatter_add($s, $i, T(DType::Float32, [2], [1, 1]))]))->withBackend('pjrt');
$u->computeInto(['s' => $st], ['s' => $st, 'i' => T(DType::Int64, [2], [0, 0])]);
try { $u->computeInto(['s' => $st], ['s' => $st, 'i' => T(DType::Int64, [2], [0, 7])]); echo "computeInto in place, out of range: no error\n"; }
catch (Throwable $e) { echo 'computeInto in place, out of range: ', get_class($e), ': ', $e->getMessage(), "\n"; }
$u->computeInto(['s' => $st], ['s' => $st, 'i' => T(DType::Int64, [2], [1, 1])]);
echo 'and then in range: ', json_encode(flat($st)), " (the failed run's values kept: the donated buffer had no other)\n";

/* a partitioned plan (the option mesh: pj_run_spmd; one device here) */
$m = (new Graph([take($t, $i)]))->withBackend('pjrt', ['mesh' => '1']);
foreach ($ins as $what => $in) { try { $r = json_encode(flat($m->compute(['t' => $tv, 'i' => $in['i']])[0])); } catch (Throwable $e) { $r = get_class($e) . ': ' . $e->getMessage(); } echo "partitioned, $what: $r\n"; }

/* asynchronously (set_waiter(), a Fiber): the run is made again synchronously and fails with the message */
$a = (new Graph([take($t, $i)]))->withBackend('pjrt', ['async_min_ns' => 0]);
$a->compute(['t' => $tv, 'i' => $ins['in range']['i']]);
$calls = 0;
set_waiter(function ($stream) use (&$calls) { $calls++; $r = [$stream]; $w = $e = null; stream_select($r, $w, $e, 5); });
$f = new Fiber(function () use ($a, $ins, $tv) { try { $a->compute(['t' => $tv, 'i' => $ins['out of range']['i']]); return 'no error'; } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } });
$f->start();
echo 'asynchronously, out of range: ', $f->getReturn(), '; the waiter was called: ', $calls > 0 ? 'yes' : 'no', "\n";
set_waiter(null);
?>
--EXPECT--
take, in range: as the reference
take, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
scatter_add, in range: as the reference
scatter_add, out of range: fails: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5
update_slice, in range: as the reference
update_slice, out of range: fails: ValueError: update_slice(): the region of length 2 does not fit axis 0 (length 5) at its start
pow, in range: as the reference
pow, out of range: fails: ValueError: Integers to negative integer powers are not allowed
scan, in range: as the reference
scan, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
while, in range: as the reference
while, out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
cond (the branch that runs), in range: as the reference
cond (the branch that runs), out of range: fails: ValueError: take(): an index is out of bounds for axis 0 with size 5
cond (the branch that does not run), out of range: as the reference
while (a predicate that takes): ValueError: pjrt: cannot translate this graph: while_loop: its predicate computes something that is checked at run time (take(): an index is out of bounds for axis 0 with size 5): a cond region has no results to report it
computeInto in place, out of range: ValueError: scatter_add(): an index is out of bounds for axis 0 with size 5
and then in range: [13,13,12,13,14] (the failed run's values kept: the donated buffer had no other)
partitioned, in range: [14,10]
partitioned, out of range: ValueError: take(): an index is out of bounds for axis 0 with size 5
asynchronously, out of range: ValueError: take(): an index is out of bounds for axis 0 with size 5; the waiter was called: yes
