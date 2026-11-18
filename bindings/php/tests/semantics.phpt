--TEST--
Every PHP interaction with an Expression has one meaning (docs/design/semantics.md): comparison like an enum case, truthy, json_encode() throws, hole names are identifiers, PHP scalars start a chain, operands(), Skein\Tensor holds a snapshot
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{DType, Tensor, TensorAggregate};
use Skein\{Expression, Input, Add, Op};

$x = new Input('x', DType::Int32, [2]);
$y = $x + 1;
$z = $x + 1;
$t = T(DType::Int32, [2], [1, 2]);
// == is identity, also against other objects and scalars: no notice, no cast, no exception; < <= > >= false both ways, <=> 1
echo json_encode([$y == $y, $y == $z, $y != $z, $y == null, $y == 0, $y == 1, $y == 'a', $y == [], $y == $t, $t == $y, $y == new stdClass]), "\n";
echo json_encode([$y < $z, $z < $y, $y > $z, $y <= $z, $z >= $y, $y < 1, 1 < $y, $y <=> $z, $z <=> $y, $y <=> $y]), "\n";
echo json_encode([in_array($y, [$x, $z]), in_array($y, [$x, $z, $y]), array_search($y, [1, null, 'y', $y])]), "\n";
switch ($y) { case null: echo "null\n"; break; case 0: echo "0\n"; break; case $z: echo "z\n"; break; case $y: echo "switch: itself\n"; break; }
$l = [$y, $z, $x];
sort($l);
echo count($l), ' sorted without an error', "\n";
// truthy, like every object: (bool), if, !, a ?Parameter guard
$bias = null;
echo json_encode([(bool) $y, !$y, $y ? 1 : 2, $y && true, $y == true, $y == false, $bias ? 'bias' : 'none', array_filter([$y, null]) === [$y]]), "\n";
// nothing computes implicitly; json_encode() throws with the right tool named
echo E(fn() => json_encode($y)), "\n", E(fn() => json_encode(['a' => $y])), "\n";
echo E(fn() => clone $y), "\n", E(fn() => serialize($y)), "\n", E(fn() => count($y)), "\n", E(function () use ($y) { foreach ($y as $v) {} }), "\n";
// Graph and Project: the same rules
$g = new Skein\Graph(['y' => $y]);
$g2 = new Skein\Graph(['y' => $y]);
echo json_encode([$g == $g, $g == $g2, $g < $g2, $g2 < $g, (bool) $g]), ' ', E(fn() => json_encode($g)), ' ', E(function () use ($g) { foreach ($g as $v) {} }), ' ', E(fn() => clone $g), "\n", $g, "\n";
$p = Skein\Project::default();
echo json_encode([$p == $p, $p == $g, (bool) $p, (string) $p === $p->explain()]), ' ', E(fn() => json_encode($p)), ' ', E(function () use ($p) { foreach ($p as $v) {} }), "\n";
// hole names are identifiers: Input, a chain's start, withInputs() renames, an operation's operand
foreach (['5', '', 'my input', 'x-y', '#1', 'é', '*', 'a.*x', 'a..b', 'a.'] as $n) echo E(fn() => new Input($n)), "\n";
echo E(fn() => Expression::of('5')), "\n", E(fn() => $y->withInputs(['x' => 'my input'])), "\n", E(fn() => new Add('1x', 1)), "\n";
echo (new Input('_ok'))->name, ' ', (new Input('a1'))->name, ' ', Expression::of('h')->name, ' ', (new Input('model.layers.0.w'))->name, ' ', (new Input('model.layers.*.w'))->name, "\n";
// a null start is an unnamed hole: filled by a chain or withInputs() by the Input itself, an error when still open at compute
$u = Expression::of(null);
echo get_debug_type($u), ' ', var_export($u->name, true), ' ', E(fn() => $u->compute()), "\n";
$s = new SplObjectStorage();
$s[$u] = T(DType::Int32, [1], [7]);
echo C($u->withInputs($s) * 2), "\n";
// PHP numbers start a chain as constants; a PHP array is never a tensor
final class Five extends Expression { public function __construct() { parent::__construct(5); } }
echo C(Expression::of(5)), C(Expression::of(2.5)), C(Expression::of(true)), ' ', get_debug_type(new Five()), ' ', C(new Five() + $x, ['x' => $t]), "\n";
echo E(fn() => $x + [1, 2]), "\n", E(fn() => $y->withInputs(['x' => [1, 2]])), "\n", E(fn() => new Skein\Graph(['y' => [1]])), "\n";

// operands(): the calling method's parameters as operands, in place, in any order
final class Affine extends Expression
{
    public function __construct(TensorAggregate|int|float|bool|string|null $x = null, TensorAggregate|int|float|bool|string|null $w = 2, TensorAggregate|int|float|bool|string|null $b = 'bias')
    {
        static::operands($b, $x, $w);
        parent::__construct($x * $w + $b);
    }
}
$a = new Affine();
echo implode(',', array_keys((new Skein\Graph(['y' => $a]))->inputs)), ' ', C($a, ['x' => $t, 'bias' => T(DType::Int32, [], [100])]), "\n";
echo C(new Affine($t, b: 1)), ' ', C(new Affine(w: 10, x: 'q', b: $t), ['q' => T(DType::Int32, [2], [3, 4])]), ' ', C(new Affine($x, 3, new Skein\Tensor($t)), ['x' => $t]), "\n";
echo E(fn() => new Affine([1, 2])), "\n", E(fn() => new Affine('my x')), "\n";
final class Loose extends Expression { public function __construct($a) { static::operands($a); parent::__construct($a + 0); } }
echo E(fn() => new Loose(new stdClass())), "\n", E(fn() => new Loose([1, 2])), "\n";
final class Copied extends Expression { public function __construct($a) { $c = $a; static::operands($c); parent::__construct($c); } }
echo E(fn() => new Copied(1)), "\n";
final class Variadic extends Expression { public function __construct(...$xs) { static::operands($xs); parent::__construct($xs[0]); } }
echo E(fn() => new Variadic(1, 2)), "\n";
echo E(fn() => Expression::operands($x)), "\n";
// a coercive-mode caller: 5 for a string|null parameter arrives as "5", which is not a hole name
final class Named extends Expression { public function __construct(TensorAggregate|string|null $a) { static::operands($a); parent::__construct($a * 1); } }
echo E(fn() => new Named(5)), "\n";
// the identity: an Expression that is its operand
final class Nothing extends Expression { public function __construct(TensorAggregate|int|float|bool|string|null $a = null) { static::operands($a); parent::__construct($a); } }
$n = new Nothing($y);
echo get_debug_type($n), ' ', $n->op->name, ' ', C($n, ['x' => $t]), ' ', C(new Nothing(3)), "\n";
// over a leaf (an Input, a Parameter, fixed numbers): its own identity node; the hole stays the Input's object (regression: refused)
$na = new Nothing();
$xi = new Input('xi', Buffers\DType::Float32, [2]);
$nx = new Nothing($xi);
$pp = new Skein\Parameter(Buffers\Tensor::fromArray([1.5, 2.5], Buffers\DType::Float32), 'pp');
echo $na->op->name, ' ', json_encode(array_keys((new Skein\Graph(['y' => $na]))->inputs)), ' ', C($na, ['a' => $t]), ' ', var_export($nx !== $xi && $nx->operands[0] === $xi, true), ' ', C($nx * 2.0, ['xi' => Buffers\Tensor::fromArray([1.0, 2.0], Buffers\DType::Float32)]), ' ',
    C(new Nothing($pp)), ' ', C(new Nothing(new Skein\Tensor(Buffers\Tensor::fromArray([7, 8], Buffers\DType::Int32)))), ' ', C(Skein\grad(new Skein\Sum(new Nothing($xi) * $xi), ['xi' => $xi])['xi'], ['xi' => Buffers\Tensor::fromArray([1.0, 2.0], Buffers\DType::Float32)]), "\n";

// Skein\Tensor: fixed numbers, a snapshot
$bt = T(DType::Int32, [2], [1, 2]);
$st = new Skein\Tensor($bt);
$e = $x + $bt;
$bt[0] = 9;
echo C($st), ' ', C($e, ['x' => T(DType::Int32, [2], [0, 0])]), ' ', S($bt), ' ', $st->op->name, ' ', $st instanceof Expression ? 'an Expression' : '?', "\n";
$held = $st->getTensor();
echo S($held), ' ', E(function () use ($held) { $held[0] = 5; }), ' ', E(fn() => clone $st), "\n";
// a read-only mapped file is held as it is; load() gives Skein\Tensor objects
$dir = sys_get_temp_dir() . '/skein-sem-' . getmypid();
@mkdir($dir);
Skein\save(['w' => T(DType::Float32, [2], [1.5, 2.5])], "$dir/w.safetensors");
$w = Skein\load("$dir/w.safetensors")->outputs['w'];
echo get_debug_type($w), ' ', C($w), ' ', C($w * 2), "\n";
unset($w);
unlink("$dir/w.safetensors");
rmdir($dir);
--EXPECTF--
[true,false,true,false,false,false,false,false,false,false,false]
[false,false,false,false,false,false,false,1,1,0]
[false,true,3]
switch: itself
3 sorted without an error
[true,false,1,true,true,false,"none",true]
Error: an Expression is a recipe; use json_encode($e->getTensor()->toArray()) for its numbers, or Skein\save() for the recipe
Error: an Expression is a recipe; use json_encode($e->getTensor()->toArray()) for its numbers, or Skein\save() for the recipe
Error: Trying to clone an uncloneable object of class Skein\Add
Exception: Serialization of 'Skein\Add' is not allowed
TypeError: count(): Argument #1 ($value) must be of type Countable|array, Skein\Add given
Error: An Expression is not iterable: iterate $e->getTensor(), its numbers
[true,false,false,false,true] Error: a Graph is a recipe; use $graph->compute() for its numbers, or Skein\save() for the recipe Error: A Graph is not iterable: its ->outputs are its results by name Error: Trying to clone an uncloneable object of class Skein\Graph
Skein\Graph(x: Int32 [2] -> y: Int32 [2])
[true,false,true,true] Error: a Project is the runtime, not data; explain() describes it Error: A Project is not iterable: explain() describes it
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "5" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "my input" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "x-y" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "#1" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "é" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "*" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "a.*x" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "a..b" is not one
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "a." is not one
ValueError: Skein\Expression::of(): Argument #1 ($start) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "5" is not one
ValueError: A hole name must be an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "my input" is not one
ValueError: Skein\Add::__construct(): Argument #1 ($a) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "1x" is not one
_ok a1 h model.layers.0.w model.layers.*.w
Skein\Input NULL ValueError: An unnamed Input is still open at compute: give the Input a name (new Input('x')) and fill it by that name, or fill it before: in a chain, or with withInputs() by the Input itself
Int32[14]
Int645Float642.5Booltrue Five Int32[6,7]
TypeError: a PHP array is not a tensor; use Tensor::fromArray()
TypeError: a PHP array is not a tensor; use Tensor::fromArray()
TypeError: Output 'y': a PHP array is not a tensor; use Tensor::fromArray()
x,bias Int32[102,104]
Int32[3,5] Int32[31,42] Int32[4,8]
TypeError: Affine::__construct(): Argument #1 ($x) must be of type Buffers\TensorAggregate|string|int|float|bool|null, array given, called in %s on line %d
ValueError: Affine::__construct(): Argument #1 ($x) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "my x" is not one
TypeError: Loose::__construct(): Argument #1 ($a) must be of type Buffers\TensorAggregate|int|float|bool|string|null, stdClass given
TypeError: Loose::__construct(): Argument #1 ($a): a PHP array is not a tensor; use Tensor::fromArray()
Error: operands(): argument 1 is not a parameter of Copied::__construct(): pass the method's parameters themselves
Error: operands(): $xs of Variadic::__construct() is variadic: pass parameters one by one
Error: Call to protected method Skein\Expression::operands() from global scope
ValueError: Named::__construct(): Argument #1 ($a) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "5" is not one
Nothing Add Int32[2,3] Int643
Contiguous ["a"] Int32[1,2] true Float32[2.0,4.0] Float32[1.5,2.5] Int32[7,8] Float32[2.0,4.0]
Int32[1,2] Int32[1,2] Int32[9,2] Tensor an Expression
Int32[1,2] Error: Cannot write to a read-only Tensor Error: Trying to clone an uncloneable object of class Skein\Tensor
Skein\Tensor Float32[1.5,2.5] Float32[3.0,5.0]
