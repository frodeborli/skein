--TEST--
Round 59: a data source (a Closure without parameters starting a chain) is never called while building (its type and shape are learned at compute, unknown until then), once per compute after; an Input with a default value fills itself unless given (not an open hole); a Callback without parameters must declare its type; an Operation is built by its class (round 61: Operation has no public constructor)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Callback, Operation, MatMul, Add, Mul, Graph};
use Skein\Where;
function F(array $v, array $s) { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s); }
function J($t) { return json_encode(($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray()); }
function E(callable $f) { try { $r = $f(); return is_object($r) ? ($r instanceof Tensor ? J($r) : get_class($r)) : var_export($r, true); } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } }

// a camera: every call is a new frame; building must not take one
$frames = 0;
$camera = function () use (&$frames): Tensor { $frames++; return F([$frames, 2 * $frames], [2]); };
$src = Expression::of($camera, new Add(null, 0.5));
$more = new Mul(new Mul($src, 2.0), new Input('gain'));                 // built on further
$g = new Graph(['y' => $more, 'z' => $src]);
$w = $more->withInputs(['gain' => F([10, 10], [2])]);
final class Cam extends Expression { public function __construct(Closure $c) { parent::__construct($c, new Mul(null, 3.0)); } }
$cam = new Cam($camera);
echo "after building: $frames frames; dtype ", $src->dtype?->name ?? 'unknown', ", shape: ", E(fn() => $src->shape), "; inputs ", json_encode(array_keys($g->inputs)), "\n";
echo J($src->getTensor()), ' ', J($src->compute()), " ($frames frames)\n";
echo J($w->getTensor()), " ($frames frames)\n";
[$y, $z] = $g->compute(['gain' => F([1, 1], [2])], 'y', 'z');
echo J($y), ' ', J($z), " ($frames frames: one per compute, shared by the outputs)\n";
echo J($cam->getTensor()), " ($frames frames)\n";
foreach (['reference:cpu'] as $dev) {   // (on every ggml device: ggml/callback.phpt's data source)
    [$r] = (new Skein\Project(backend: 'auto', options: ['devices' => [$dev]]))->compute(new Graph(['z' => $src]), [], 'z');
    echo "$dev: ", J($r), "\n";
}
echo E(fn() => Expression::of(fn() => 5)->getTensor()), "\n";
echo E(fn() => Expression::of(fn() => new Add(F([1], [1]), 1.0))->getTensor()), "\n";
echo E(fn() => Expression::of(function () { throw new RuntimeException('no camera'); })->getTensor()), "\n";
// a Callback object of no parameters: declared, or refused (never called to learn its type)
echo E(fn() => new Callback(fn() => F([1], [1]))), "\n";
echo E(fn() => (new Callback(fn() => F([4, 5], [2]), dtype: DType::Float32, shape: [2]))->getTensor()), "\n";

// an Input with a default value
$training = new Input('training', DType::Bool, [], default: false);
$e = new Where($training, F([1], [1]), F([2], [1]));
echo J($e->getTensor()), ' ', J($e->compute(['training' => true])), ' ', J($e->withInputs(['training' => true])->getTensor()), ' ', json_encode(array_keys((new Graph(['y' => $e]))->inputs)), "\n";
$x = new Input('x', DType::Float32, [1], default: F([7], [1]));
echo J((new Add($x, 1.0))->getTensor()), ' ', J((new Add($x, 1.0))->compute(['x' => F([1], [1])])), "\n";
$u = new Input();
echo J(Expression::of('v', new Where($training, new Mul($u, 0.0), $u))->compute(['v' => F([3], [1])])), "\n";   // a stage: the default does not count as its hole
echo E(fn() => new Input('n', default: 'no')), "\n";
$k = new Mul(new Input('h', DType::Float32, [], default: 2.5), 2.0);   // (a scalar default: a 0-d Tensor; the Input object dropped, kept by $k)
gc_collect_cycles();
echo J($k->getTensor()), "\n";

// (round 61) Operation has no public constructor: an operation is built by its class
echo E(fn() => new Operation('matmul', ['a' => F([1, 2], [1, 2]), 'b' => F([3, 4], [2, 1])])), ' ', get_class(new MatMul(F([1], [1, 1]), F([1], [1, 1]))), "\n";
?>
--EXPECT--
after building: 0 frames; dtype unknown, shape: Error: The rank of this Expression is unknown; inputs ["gain"]
[1.5,2.5] [2.5,4.5] (2 frames)
[70,130] (3 frames)
[9,17] [4.5,8.5] (4 frames: one per compute, shared by the outputs)
[15,30] (5 frames)
reference:cpu: [6.5,12.5]
TypeError: A data source (a Closure without parameters) returns a Buffers\Tensor, or an Expression without holes; int given
[2]
RuntimeException: no camera
ValueError: A Callback without parameters needs its result's dtype: and shape: declared (or start a chain with the Closure: a data source, whose type is learned at compute)
[4,5]
[2] [1] [1] ["training"]
[8] [2]
[3]
TypeError: Skein\Input::__construct(): Argument #4 ($default) must be a Buffers\Tensor, a bool, an int, a float or null, string given
5
Error: Call to private Skein\Operation::__construct() from global scope Skein\MatMul
