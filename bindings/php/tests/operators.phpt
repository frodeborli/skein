--TEST--
Operators on tensors and expressions, the boolean guard, identity comparison
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{add, where};

$t = T(DType::Float32, [3], [1, 2, 3]);
$u = T(DType::Float32, [3], [10, 20, 30]);
$i = T(DType::Int32, [3], [7, -7, 9]);
$x = new Input('x', DType::Float32, [3]);
// operators on tensors build expressions: nothing is computed
$e = $t + $u;
echo get_debug_type($e), ' ', $e->op->name, ' ', C($e), "\n";
echo C($t - $u), C($t * $u), C($t / $u), C($t ** 2), C($i % 4), C(-$t), C($t + 1), C(1 + $t), C(2 - $t), C(2 * $t), C(1 / $t), C(2 ** $t), C($t - 0.5), C(10 % $i), "\n";
echo C($i / 2), C($i * 2.5), C(-$i), C($i ** 2), C($i % -4), C($i + $i), "\n";
// operators on expressions
$y = ($x * 2 + 1) / ($x + 1) - $x ** 2 % 5;
echo $y->dtype->name, ' ', C($y, ['x' => $t]), "\n";
echo C(-$x, ['x' => $t]), $x->op->name, ' ', (-$x)->op->name, ' ', ($x * -1)->op->name, ' ', ($x * -2)->op->name, ' ', ($x * 1)->op->name, ' ', (-$x)->dtype->name, "\n";
echo E(fn() => -T(DType::Bool, [1])), "\n";
// compound assignment
$v = $t;
$v += 1;
$v *= 2;
echo get_debug_type($v), ' ', C($v), ' ', S($t), "\n";
$w = $x; $w -= $x; $w **= 2;
echo C($w, ['x' => $t]), "\n";
// mixed tensor and expression
echo C($t + $x, ['x' => $u]), C($x - $t, ['x' => $u]), C($i * $x, ['x' => $t]), C($x % $i, ['x' => $t]), "\n";
// integer scalar on the left of % : PHP converts a float on the left to int before we are asked
echo C(5 % $i), "\n";
// unsupported operands: the engine's TypeError
echo E(fn() => $t + 'a'), "\n", E(fn() => $t + [1]), "\n", E(fn() => $x . 'a'), "\n", E(fn() => $x << 1), "\n", E(fn() => $x & 1), "\n", E(fn() => ~$x), "\n", E(fn() => $x + null), "\n", E(fn() => $t + new stdClass), "\n", E(function () use ($x) { $y = $x; $y++; }), "\n";
// errors of the operation itself
echo E(fn() => $t + T(DType::Float32, [4])), "\n", E(fn() => T(DType::Bool, [1]) + T(DType::Bool, [1])), "\n", E(fn() => T(DType::UInt64, [1]) + T(DType::Int8, [1])), "\n", E(fn() => $x / T(DType::Complex64, [3]) % 2), "\n";
// 0-d tensors and expressions
echo C(T(DType::Int32, [], [5]) + T(DType::Int32, [], [6])), C(T(DType::Int32, [], [5]) * 2), "\n";
// the boolean guard
foreach ([
    'if' => function () use ($x) { if ($x) return 'true'; return 'false'; },
    'bool cast' => fn() => (bool) $x,
    'not' => fn() => !$x,
    'and' => fn() => $x && true,
    'or' => fn() => false || $x,
    'ternary' => fn() => $x ? 1 : 2,
    'while' => function () use ($x) { while ($x) { break; } },
    'filter' => fn() => array_filter([$x]),
    'compare <' => fn() => \Skein\less($x, 1) ? 1 : 2,
    'match' => fn() => match (true) { (bool) $x => 1, default => 2 },
    'in_array' => fn() => in_array($x, [1, 2]),
    'string' => fn() => (string) $x,
    'array' => fn() => count((array) $x),
] as $name => $f) echo "$name: ", E($f), "\n";
// comparisons are object identity
$x2 = $x + 1;
echo var_export($x2 == $x2, true), var_export($x2 == ($x + 1), true), var_export($x2 === $x2, true), var_export($x2 != ($x + 1), true), var_export($x == $x, true), var_export(new Input('q') == new Input('q'), true), "\n";
echo json_encode(array_map(fn($e) => $e === $x2, [$x2, $x])), ' ', var_export(in_array($x2, [$x, $x + 1]), true), var_export(in_array($x2, [$x, $x2], true), true), "\n";
--EXPECT--
Skein\Expression Add Float32[11.0,22.0,33.0]
Float32[-9.0,-18.0,-27.0]Float32[10.0,40.0,90.0]Float32[0.10000000149011612,0.10000000149011612,0.10000000149011612]Float32[1.0,4.0,9.0]Int32[3,1,1]Float32[-1.0,-2.0,-3.0]Float32[2.0,3.0,4.0]Float32[2.0,3.0,4.0]Float32[1.0,0.0,-1.0]Float32[2.0,4.0,6.0]Float32[1.0,0.5,0.3333333432674408]Float32[2.0,4.0,8.0]Float32[0.5,1.5,2.5]Int32[3,-4,1]
Float64[3.5,-3.5,4.5]Float64[17.5,-17.5,22.5]Int32[-7,7,-9]Int32[49,49,81]Int32[-1,-3,-3]Int32[14,-14,18]
Float32 Float32[0.5,-2.3333334922790527,-2.25]
Float32[-1.0,-2.0,-3.0]Input Neg Neg Mul Mul Float32
Skein\Expression
Skein\Expression Float32[4.0,6.0,8.0] Float32[1.0,2.0,3.0]
Float32[0.0,0.0,0.0]
Float32[11.0,22.0,33.0]Float32[9.0,18.0,27.0]Float32[7.0,-14.0,27.0]Float32[1.0,-5.0,3.0]
Int32[5,-2,5]
TypeError: Unsupported operand types: Buffers\Tensor + string
TypeError: Unsupported operand types: Buffers\Tensor + array
"Skein\\Expression(input) (an input without a value: Skein\\eager() binds them)a"
TypeError: Unsupported operand types: Skein\Input << int
TypeError: Unsupported operand types: Skein\Input & int
TypeError: Cannot perform bitwise not on Skein\Input
TypeError: Unsupported operand types: Skein\Input + null
TypeError: Unsupported operand types: Buffers\Tensor + stdClass
null
ValueError: Shapes [3] and [4] cannot be broadcast together
TypeError: add() is not defined for bool operands; use bitwise_and()/bitwise_or() for logic, or cast() them to a number first (cast($x, DType::Int64))
TypeError: Cannot promote UInt64 and Int8: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type
TypeError: remainder() is not defined for complex operands; use div() and the real or imaginary parts instead
Int3211Int3210
if: Error: an Expression has no truth value; use Skein\where()
bool cast: Error: an Expression has no truth value; use Skein\where()
not: Error: an Expression has no truth value; use Skein\where()
and: Error: an Expression has no truth value; use Skein\where()
or: Error: an Expression has no truth value; use Skein\where()
ternary: Error: an Expression has no truth value; use Skein\where()
while: Error: an Expression has no truth value; use Skein\where()
filter: Error: an Expression has no truth value; use Skein\where()
compare <: Error: an Expression has no truth value; use Skein\where()
match: Error: an Expression has no truth value; use Skein\where()
in_array: Error: An Expression cannot be compared with int; comparisons of Expressions are object identity, use Skein\less() or Skein\equal() to compare values
string: "Skein\\Expression(input) (an input without a value: Skein\\eager() binds them)"
array: 0
truefalsetruetruetruefalse
[true,false] falsetrue
