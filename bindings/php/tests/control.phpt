--TEST--
while_loop_op(), cond_op(), custom_vjp_op(): values and gradients (grad() against central finite differences, Float64; the reference backend runs the graph in parts and drives the loops), errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/grad.inc';
require __DIR__ . '/control.inc';
use Buffers\{Buffer, DType};
use Skein\Input;
use function Skein\{while_loop_op, cond_op, custom_vjp_op, sum, less, grad, cast, sin, floor_divide};
foreach (ctl_cases() as $name => [$vals, $f]) echo gfd_check($name, $vals, $f, 1e-6), "\n";

/* the values: an iteration count that depends on the data, and the loop's results as the iterations done by hand */
$a = Buffer::fromString(pack('e*', 2.0, 9.0, 0.25, 100.0))->view(DType::Float64, [4]);
[$r, $n] = ctl_newton(Skein\cast($a, DType::Float64), 50);
printf("newton: %s in %d iterations\n", json_encode(array_map(fn($v) => \round($v, 12), $r->compute()->toArray())), $n->compute()->toArray());
[$r, $n] = ctl_newton(Skein\cast($a, DType::Float64), 4);
printf("newton, max_trips 4: %d iterations\n", $n->compute()->toArray());
$x = new Input('x', DType::Float64, []);
[$y] = while_loop_op(less($x, 0.0), [$x * 2.0], [$x], [cast(3.0, DType::Float64)], 0);
printf("max_trips 0: %s\n", $y->compute()->toArray());
/* a Bool carry in a bounded loop (its stack of states is a Bool tensor: was refused as "a bool tensor can only hold bool values"), with grad() */
$z = new Input('z', DType::Float64, []); $go = new Input('go', DType::Bool, []); $z0 = new Input('z0', DType::Float64, []);
[$zr, $gr] = while_loop_op($go, [$z * 1.5, less($z * 1.5, 10.0)], [$z, $go], [$z0, less($z0, 10.0)], 20);
$zv = ['z0' => Buffer::fromString(pack('e', 1.0))->view(DType::Float64, [])];
printf("Bool carry: %s, still going %s, d/dz0 %s\n", gfd_compute($zr, $zv)->toArray(), json_encode(gfd_compute($gr, $zv)->toArray()), gfd_compute(grad($zr, ['z0' => $z0])['z0'], $zv)->toArray());

/* custom_vjp: grad() uses the given gradient, not the function's (a straight-through estimator) */
$u = new Input('u', DType::Float64, [3]); $ct = new Input('ct', DType::Float64, [3]); $v = new Input('v', DType::Float64, [3]);
[$q] = custom_vjp_op([floor_divide($u, 1.0)], [$u], [$ct], [$ct], [$v]);
$vals = ['v' => Buffer::fromString(pack('e*', 0.4, 1.6, -2.2))->view(DType::Float64, [3])];
printf("straight-through: %s, gradient %s\n", json_encode($q->compute($vals)->toArray()), json_encode(gfd_compute(grad(sum($q * 3.0), ['v' => $v])['v'], $vals)->toArray()));

/* only the chosen branch runs: the other one would fail (an index out of range) */
$i = new Input('i', DType::Int64, []);
$p = new Input('p', DType::Int64, []);
$tab = Buffer::fromString(pack('e*', 10.0, 20.0, 30.0))->view(DType::Float64, [3]);
[$c] = cond_op(less($i, 3), [Skein\reshape(Skein\take($tab, Skein\reshape($p, [1])), [])], [cast(-1.0, DType::Float64)], [$p], [$i]);
foreach ([1, 7] as $iv) printf("cond i=%d: %s\n", $iv, $c->compute(['i' => Skein\cast($iv, DType::Int64)->compute()])->toArray());

/* a model directory (Skein\save()) keeps the loops and branches with their bodies (it refused them); a gradient's graph reads the saved states */
$d = sys_get_temp_dir() . '/skein-control-' . getmypid();
$cv = ['a' => Buffer::fromString(pack('e*', 2.0, 9.0, 0.25, 100.0))->view(DType::Float64, [4])];
$ai = new Input('a', DType::Float64, [4]);
[$r, $n] = ctl_newton($ai, 50);
$br = ctl_branch(['a' => $ai, 'c' => ctl_scalar(1.5)]);
$hi = new Input('h0', DType::Float64, [2, 3]);
$cv['h0'] = Buffer::fromString(pack('e*', 0.1, -0.4, 0.3, 0.6, 0.2, -0.1))->view(DType::Float64, [2, 3]);
$st = ['loop and branch' => new Skein\Graph(['r' => $r, 'n' => $n, 'b' => $br, 'w' => ctl_rnn(['h0' => $hi, 'W' => Skein\broadcast_to(sum($ai) * 0.01, [3, 3]), 's' => ctl_scalar(0.8)], 10)[0]])];
foreach ($st as $what => $g) {
    Skein\save($g, $d);
    $g2 = Skein\load($d);
    $same = true;
    foreach (array_map(null, $g->compute($cv), $g2->compute($cv)) as [$p, $q]) $same = $same && $p->toArray() === $q->toArray();
    printf("save and load, %s: %s\n", $what, $same ? 'the same results' : 'other results');
}
try { Skein\save(new Skein\Graph(['g' => grad(sum($r), ['a' => $ai])['a']]), $d); echo "saved a gradient\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
foreach (glob("$d/*") as $f) unlink($f);
@rmdir($d);

/* errors */
$h = new Input('h', DType::Float32, [3]);
foreach ([
    'grad of an unbounded loop' => fn() => grad(sum(while_loop_op(less(sum($h), 9.0), [$h * 2.0], [$h], [$h + 0.0])[0]), ['h' => $h]),
    'a predicate that is no 0-d Bool' => fn() => while_loop_op($h, [$h], [$h], [$h]),
    'a next carry of another type' => fn() => while_loop_op(less(sum($h), 9.0), [sum($h)], [$h], [$h]),
    'a parameter that is no input' => fn() => while_loop_op(less(sum($h), 9.0), [$h], [$h * 2.0], [$h]),
    'branches of other types' => fn() => cond_op(less(sum($h), 0.0), [$h], [sum($h)]),
    'a cotangent of another type' => fn() => custom_vjp_op([$h * 2.0], [$h], [new Input('c2', DType::Float32, [4])], [null], [$h]),
    'max_trips below -1' => fn() => while_loop_op(less(sum($h), 9.0), [$h], [$h], [$h], -2),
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
a parameter that is no input: %s: while_loop(): the body's parameters must be Inputs (parameter 0 is not)
branches of other types: %s: cond(): result 0 has another type in the false branch than in the true one
a cotangent of another type: %s: custom_vjp(): the cotangent of result 0 has another type than the result
max_trips below -1: %s: while_loop(): max_trips must be -1 (unbounded) or at least 0
