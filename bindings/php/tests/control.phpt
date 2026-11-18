--TEST--
WhileLoop, Cond, CustomVjp: values and gradients (grad() against central finite differences, Float64; the reference backend runs the graph in parts and drives the loops), errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/grad.inc';
require __DIR__ . '/control.inc';
use Buffers\{Buffer, DType};
use Skein\Input;
use function Skein\grad;
use Skein\{BroadcastTo, Cast, Cond, CustomVjp, FloorDivide, Less, Reshape, Sum, Take, WhileLoop};
foreach (ctl_cases() as $name => [$vals, $f]) echo gfd_check($name, $vals, $f, 1e-6), "\n";

/* the values: an iteration count that depends on the data, and the loop's results as the iterations done by hand */
$a = Buffer::fromString(pack('e*', 2.0, 9.0, 0.25, 100.0))->view(DType::Float64, [4]);
[$r, $n] = ctl_newton(new Cast($a, DType::Float64), 50);
printf("newton: %s in %d iterations\n", json_encode(array_map(fn($v) => \round($v, 12), $r->compute()->toArray())), $n->compute()->toArray());
[$r, $n] = ctl_newton(new Cast($a, DType::Float64), 4);
printf("newton, max_trips 4: %d iterations\n", $n->compute()->toArray());
$y = new WhileLoop(fn($c) => new Less($c['x'], 0.0), fn($c) => ['x' => $c['x'] * 2.0], ['x' => new Cast(3.0, DType::Float64)], 0);
printf("max_trips 0: %s\n", $y->compute()->toArray());
/* a Bool carry in a bounded loop (its stack of states is a Bool tensor: was refused as "a bool tensor can only hold bool values"), with grad() */
$z0 = new Input('z0', DType::Float64, []);
$wl = new WhileLoop(fn($c) => $c['go'], fn($c) => ['z' => $c['z'] * 1.5, 'go' => new Less($c['z'] * 1.5, 10.0)], ['z' => $z0, 'go' => new Less($z0, 10.0)], 20);
[$zr, $gr] = [$wl->carries['z'], $wl->carries['go']];
$zv = ['z0' => Buffer::fromString(pack('e', 1.0))->view(DType::Float64, [])];
printf("Bool carry: %s, still going %s, d/dz0 %s\n", gfd_compute($zr, $zv)->toArray(), json_encode(gfd_compute($gr, $zv)->toArray()), gfd_compute(grad($zr, ['z0' => $z0])['z0'], $zv)->toArray());

/* custom_vjp: grad() uses the given gradient, not the function's (a straight-through estimator) */
$v = new Input('v', DType::Float64, [3]);
$q = new CustomVjp(fn($a) => new FloorDivide($a['u'], 1.0), fn($a, $out, $ct) => ['u' => $ct], ['u' => $v]);
$vals = ['v' => Buffer::fromString(pack('e*', 0.4, 1.6, -2.2))->view(DType::Float64, [3])];
printf("straight-through: %s, gradient %s\n", json_encode($q->compute($vals)->toArray()), json_encode(gfd_compute(grad(new Sum($q * 3.0), ['v' => $v])['v'], $vals)->toArray()));

/* only the chosen branch runs: the other one would fail (an index out of range) */
$i = new Input('i', DType::Int64, []);
$tab = Buffer::fromString(pack('e*', 10.0, 20.0, 30.0))->view(DType::Float64, [3]);
$c = new Cond(new Less($i, 3), fn($o) => new Reshape(new Take($tab, new Reshape($o['p'], [1])), []), fn($o) => new Cast(-1.0, DType::Float64), ['p' => $i]);
foreach ([1, 7] as $iv) printf("cond i=%d: %s\n", $iv, $c->compute(['i' => (new Cast($iv, DType::Int64))->compute()])->toArray());

/* a model directory (Skein\save()) keeps the loops and branches with their bodies (it refused them); a gradient's graph reads the saved states */
$d = sys_get_temp_dir() . '/skein-control-' . getmypid();
$cv = ['a' => Buffer::fromString(pack('e*', 2.0, 9.0, 0.25, 100.0))->view(DType::Float64, [4])];
$ai = new Input('a', DType::Float64, [4]);
[$r, $n] = ctl_newton($ai, 50);
$br = ctl_branch(['a' => $ai, 'c' => ctl_scalar(1.5)]);
$hi = new Input('h0', DType::Float64, [2, 3]);
$cv['h0'] = Buffer::fromString(pack('e*', 0.1, -0.4, 0.3, 0.6, 0.2, -0.1))->view(DType::Float64, [2, 3]);
$st = ['loop and branch' => new Skein\Graph(['r' => $r, 'n' => $n, 'b' => $br, 'w' => ctl_rnn(['h0' => $hi, 'W' => new BroadcastTo(new Sum($ai) * 0.01, [3, 3]), 's' => ctl_scalar(0.8)], 10)[0]])];
foreach ($st as $what => $g) {
    Skein\save($g, $d);
    $g2 = Skein\load($d);
    $same = true;
    foreach (array_map(null, $g->compute($cv), $g2->compute($cv)) as [$p, $q]) $same = $same && $p->toArray() === $q->toArray();
    printf("save and load, %s: %s\n", $what, $same ? 'the same results' : 'other results');
}
try { Skein\save(new Skein\Graph(['g' => grad(new Sum($r), ['a' => $ai])['a']]), $d); echo "saved a gradient\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
foreach (glob("$d/*") as $f) unlink($f);
@rmdir($d);

/* errors */
$h = new Input('h', DType::Float32, [3]);
foreach ([
    'grad of an unbounded loop' => fn() => grad(new Sum(new WhileLoop(fn($c) => new Less(new Sum($c['h']), 9.0), fn($c) => ['h' => $c['h'] * 2.0], ['h' => $h + 0.0])), ['h' => $h]),
    'a predicate that is no 0-d Bool' => fn() => new WhileLoop(fn($c) => $c['h'], fn($c) => $c, ['h' => $h]),
    'a next carry of another type' => fn() => new WhileLoop(fn($c) => new Less(new Sum($c['h']), 9.0), fn($c) => ['h' => new Sum($c['h'])], ['h' => $h]),
    'carries under other keys' => fn() => new WhileLoop(fn($c) => new Less(new Sum($c['h']), 9.0), fn($c) => ['g' => $c['h']], ['h' => $h]),
    'branches of other types' => fn() => new Cond(new Less(new Sum($h), 0.0), fn() => $h, fn() => new Sum($h)),
    'a gradient of another type than its argument' => fn() => grad(new Sum(new CustomVjp(fn($a) => $a['h'] * 2.0, fn($a, $out, $ct) => ['h' => new Sum($ct)], ['h' => $h])), ['h' => $h]),
    'max_trips below -1' => fn() => new WhileLoop(fn($c) => new Less(new Sum($c['h']), 9.0), fn($c) => $c, ['h' => $h], -2),
] as $what => $f) try { $f(); echo "$what: no error\n"; } catch (Throwable $e) { echo "$what: ", get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECTF--
while_loop: an RNN to a limit (an integer carry; values from outside): ok
while_loop: stopped by max_trips: ok
while_loop: Newton square roots (data-dependent count): ok
cond: true branch: ok
cond: false branch: ok
cond inside a while_loop: ok
while_loop inside cond: ok
custom_vjp: sin(u) w with its own exact gradient: ok
grad of grad through a while_loop (second order): ok
newton: [1.414213562373,3,0.5,10] in 8 iterations
newton, max_trips 4: 4 iterations
max_trips 0: 3
Bool carry: 11.390625, still going false, d/dz0 11.390625
straight-through: [0,1,-3], gradient [3,3,3]
cond i=1: 20
cond i=7: -1
save and load, loop and branch: the same results
%s: save(): the graph reads the saved states of a while_loop (a gradient's): save the forward graph
grad of an unbounded loop: %s: grad() of while_loop(): the loop has no max_trips: reverse mode needs the states of every iteration, give the most iterations it may run (max_trips) to keep them
a predicate that is no 0-d Bool: %s: while_loop(): the predicate must be a 0-d Bool
a next carry of another type: %s: while_loop(): the body's next value of carry 0 has another type than the carry
carries under other keys: ValueError: Skein\WhileLoop: the body must return the carries under the keys of $init
branches of other types: %s: cond(): result 0 has another type in the false branch than in the true one
a gradient of another type than its argument: %s: custom_vjp(): the gradient of parameter 0 has another type than the parameter
max_trips below -1: %s: while_loop(): max_trips must be -1 (unbounded) or at least 0
