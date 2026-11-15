--TEST--
Round 58: one class per operation (generated from the table), Operation sealed, Expression abstract; every node Skein makes (functions, gradients, ONNX imports) is its operation's class; op and operands on every Expression; holes as null or a name; enums for fixed settings
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein not loaded'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Expression, Operation, Input, Parameter, MatMul, Add, Sum, Clamp, PermuteDims, CrossEntropy, Precision, Reduction, Op};
function F(array $v, array $s) { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s); }
function J($t) { return json_encode($t->toArray()); }
function E(callable $f) { try { $r = $f(); return is_object($r) ? get_class($r) : var_export($r, true); } catch (Throwable $e) { return get_class($e) . ': ' . $e->getMessage(); } }

// the functions are shortcuts: they return the operation's class
$a = F([1, 2, 3, 4], [2, 2]);
$m = Skein\matmul($a, $a);
echo get_class($m), ' ', $m->op->name, ' ', $m instanceof Operation ? 'an Operation' : '?', ' ', count($m->operands), "\n";
echo get_class(Skein\add($a, 1)), ' ', get_class(Skein\sum($a)), ' ', get_class($a + Skein\add($a, 0)), "\n";
// the classes take the function's arguments; null or a string operand is a hole (null: the operand's name)
$mm = new MatMul(null, 'w', Precision::Highest);
echo implode(',', array_map(fn($o) => $o->name, $mm->operands)), ' ', J($mm->compute(['a' => $a, 'w' => $a])), "\n";
echo J((new Clamp(F([-1, 0.5, 2], [3]), 0.0, 1.0))->getTensor()), ' ', J((new Clamp(F([-1, 0.5, 2], [3]), max: 0.25))->getTensor()), "\n";
echo J((new CrossEntropy(F([1, 2, 1, 2], [2, 2]), Buffer::fromString(pack('q*', 1, 0))->view(DType::Int64, [2]), Reduction::None))->getTensor()), "\n";
// the general form
$o = new Operation('matmul', ['a' => null, 'b' => $a], ['precision' => Precision::High]);
echo get_class($o), ' ', $o->op->name, ' ', J($o->compute(['a' => $a])), "\n";
echo E(fn() => new Operation('nope')), "\n";
echo E(fn() => new Operation('topk', [$a], ['k' => 1])), "\n";
// Operation is sealed, Expression abstract, the classes final
class Mine extends Operation { public function __construct() {} }
echo E(fn() => new Mine()), "\n";
echo E(fn() => new Skein\Neg(1.0) instanceof Expression), ' ', (new ReflectionClass(MatMul::class))->isFinal() ? 'final' : 'open', ' ', (new ReflectionClass(Expression::class))->isAbstract() ? 'abstract' : 'concrete', "\n";
// MatMul takes no plain numbers; its precision is an enum
echo E(fn() => new MatMul(2, $a)), "\n";
echo E(fn() => new MatMul($a, $a, 'high')), "\n";
// gradients are built of classes too
$w = new Parameter(F([1, 2, 3, 4], [2, 2]));
[$g] = Skein\grad(Skein\sum(Skein\matmul(new Input('x', DType::Float32, [2, 2]), $w)), [$w]);
$classes = [];
$st = [$g];
while ($st) { $e = array_pop($st); if (!$e instanceof Expression) continue; $classes[get_class($e)] = true; foreach ($e->operands as $q) $st[] = $q; }
ksort($classes);
echo implode(' ', array_keys($classes)), "\n";
// so are the nodes of an ONNX import
$classes = [];
$st = array_values(Skein\onnx\load(__DIR__ . '/onnx/models/A.onnx')->outputs);
while ($st) { $e = array_pop($st); if (!$e instanceof Expression) continue; $classes[get_class($e)] = true; foreach ($e->operands as $q) $st[] = $q; }
ksort($classes);
echo implode(' ', array_keys($classes)), ' ', isset($classes['Skein\\Expression']) ? 'a bare Expression' : 'none bare', "\n";
// a clamp of an integer tensor: the limits rounded inwards; min above max is an error
echo J(Skein\clamp(Buffer::fromString(pack('q*', -3, 1, 5))->view(DType::Int64, [3]), -1.5, 2.5)->getTensor()), ' ', E(fn() => Skein\clamp($a, 2.0, 1.0)), "\n";
echo Op::Clamp->value, ' ', Op::Callback->value, "\n";
?>
--EXPECT--
Skein\MatMul Matmul an Operation 2
Skein\Add Skein\Sum Skein\Add
a,w [[7,10],[15,22]]
[0,0.5,1] [-1,0.25,0.25]
[0.31326165795326233,1.31326162815094]
Skein\Operation Matmul [[7,10],[15,22]]
ValueError: Skein\Operation::__construct(): Argument #1 ($op) is not an operation of Skein: no function Skein\nope()
TypeError: Skein\topk() gives array, not one Expression: no class of one node is built of it
Error: Skein\Operation is sealed: Mine cannot extend it (an operation is one node of Skein's; extend Skein\Expression to build your own)
true final abstract
TypeError: Skein\MatMul::__construct(): Argument #1 ($a) must be of type Buffers\Tensor|Skein\Expression|string|null, int given
TypeError: Skein\MatMul::__construct(): Argument #3 ($precision) must be of type ?Skein\Precision, string given
Skein\BroadcastTo Skein\Cast Skein\Full Skein\Input Skein\MatMul Skein\PermuteDims Skein\Reshape
Skein\Add Skein\Input Skein\MatMul Skein\Maximum Skein\Operation Skein\Sum none bare
[-1,1,2] ValueError: clamp(): min 2 is above max 1
clamp callback
