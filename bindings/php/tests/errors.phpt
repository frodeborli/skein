--TEST--
Errors on the line that builds the expression; closed classes and read-only properties
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{reshape, permute_dims, broadcast_to, slice, pad, flip, update_slice, neg, exp, add, sum, matmul, take, cast, where, full, arange, contiguous};

// errors surface on the line that builds the expression (dtype and shape are inferred immediately)
$x = T(DType::Float32, [2, 3]);
$i = T(DType::Int32, [2, 3]);
echo E(fn() => reshape($x, [4])), "\n", E(fn() => reshape($x, [-1, -1])), "\n", E(fn() => reshape($x, [-1, 4])), "\n", E(fn() => reshape($x, [-2])), "\n", E(fn() => reshape($x, [1, 2, 3, 1, 1, 1, 1, 1, 1])), "\n", E(fn() => reshape($x, ['a'])), "\n";
echo E(fn() => permute_dims($x, [0])), "\n", E(fn() => permute_dims($x, [0, 0])), "\n", E(fn() => permute_dims($x, [0, 2])), "\n", E(fn() => permute_dims($x, [1.5, 0])), "\n";
echo E(fn() => broadcast_to($x, [3])), "\n", E(fn() => broadcast_to($x, [4, 3])), "\n", E(fn() => broadcast_to($x, [3, 3])), "\n", E(fn() => broadcast_to($x, [-1])), "\n";
echo E(fn() => slice($x, [[0, 1], [0, 1], [0, 1]])), "\n", E(fn() => slice($x, [[0, 1, 0]])), "\n", E(fn() => slice($x, [[0, 'a']])), "\n", E(fn() => slice($x, [0])), "\n", E(fn() => slice($x, [[0, 1, 2, 3]])), "\n", E(fn() => slice($x, [[T(DType::Int32, [2]), 1]])), "\n", E(fn() => slice($x, [[T(DType::Float32, []), 1]])), "\n", E(fn() => slice($x, [[0, 1, 1.5]])), "\n";
echo E(fn() => pad($x, [[1, 1]])), "\n", E(fn() => pad($x, [[1, 1], [-1, 0]])), "\n", E(fn() => pad($x, [[1], [1, 1]])), "\n", E(fn() => pad($i, [[1, 1], [0, 0]], 1.5)), "\n", E(fn() => pad(T(DType::Bool, [1]), [[1, 1]], 1)), "\n";
echo E(fn() => flip($x, 2)), "\n", E(fn() => flip($x, [0, 0])), "\n", E(fn() => flip($x, 'a')), "\n";
echo E(fn() => update_slice($x, T(DType::Float32, [1, 4]), [0, 0])), "\n", E(fn() => update_slice($x, T(DType::Float32, [1, 1]), [2, 0])), "\n", E(fn() => update_slice($x, $i, [0, 0])), "\n", E(fn() => update_slice($x, T(DType::Float32, [2]), [0, 0])), "\n", E(fn() => update_slice($x, T(DType::Float32, [1, 1]), [0])), "\n", E(fn() => update_slice($x, T(DType::Float32, [1, 1]), [-1, 0])), "\n", E(fn() => update_slice($x, 1.0, [0, 0])), "\n";
echo E(fn() => neg(T(DType::Bool, [1]))), "\n", E(fn() => exp($i)), "\n", E(fn() => Skein\log(true)), "\n", E(fn() => Skein\sqrt(T(DType::Bool, [1]))), "\n";
echo E(fn() => add($x, 'a')), "\n", E(fn() => add($x, null)), "\n", E(fn() => add($x, [1])), "\n", E(fn() => add($x, new stdClass)), "\n", E(fn() => add($x)), "\n", E(fn() => neg()), "\n", E(fn() => add($x, $x, $x)), "\n";
echo E(fn() => cast($x, 'float32')), "\n", E(fn() => cast($x)), "\n", E(fn() => where($x, $x, $x)), "\n";
echo E(fn() => Skein\bitwise_and($x, $x)), "\n", E(fn() => Skein\bitwise_left_shift(T(DType::Bool, [1]), 1)), "\n", E(fn() => Skein\floor_divide(T(DType::Complex64, [1]), 1)), "\n", E(fn() => Skein\maximum(T(DType::Complex64, [1]), 1)), "\n", E(fn() => Skein\less(T(DType::Complex64, [1]), 1)), "\n";
echo E(fn() => add(T(DType::UInt64, [1]), T(DType::Int8, [1]))), "\n", E(fn() => add(T(DType::Float16, [1]), T(DType::BFloat16, [1]))), "\n", E(fn() => add(T(DType::Float8E4M3, [1]), T(DType::Float8E5M2, [1]))), "\n", E(fn() => add(T(DType::Complex32, [1]), T(DType::BFloat16, [1]))), "\n", E(fn() => add(T(DType::Float8E5M2, [1]), T(DType::Float32, [1]))->dtype->name), "\n";
// a Tensor of another extension's class is not an operand; closed classes
echo E(fn() => new Expression()), "\n", E(fn() => clone add($x, $x)), "\n", E(fn() => serialize(add($x, $x))), "\n", E(function () { $o = new Input('a'); $o->undefined = 1; }), "\n", E(fn() => new Input('')), "\n", E(fn() => new Input('a', null, [1, -1])), "\n", E(fn() => new Input('a', null, [1.5])), "\n", E(fn() => new Input('a', null, [1, 2, 3, 4, 5, 6, 7, 8, 9])), "\n", E(fn() => new Input()), "\n";
$in = new Input('a');
echo E(fn() => $in->__construct('b')), "\n";
// read-only properties
$e = add($x, 1);
foreach (['op', 'operands', 'attributes', 'dtype', 'shape', 'ndim', 'name'] as $p) echo E(function () use ($e, $p) { $e->$p = 1; }), "\n";
echo E(function () use ($e) { unset($e->op); }), "\n";
echo E(function () use ($e) { $e[0] = 1; }), "\n", E(function () use ($e) { unset($e[0]); }), "\n", E(function () use ($e) { $e[] = 1; }), "\n", E(fn() => $e['a']), "\n", E(fn() => $e[1.5]), "\n", E(fn() => $e[5]), "\n", E(fn() => $e[-1]), "\n", var_export(isset($e[0]), true), var_export(isset($e['a']), true), "\n";
--EXPECT--
ValueError: Cannot reshape a tensor of shape [2, 3] into [4]
ValueError: Skein\reshape(): Argument #2 ($shape) can contain at most one -1
ValueError: Cannot reshape a tensor of shape [2, 3] (6 elements) into the requested shape with one inferred dimension
ValueError: Skein\reshape(): Argument #2 ($shape) must not contain -2
ValueError: Skein\reshape(): Argument #2 ($shape) must have at most 8 entries
TypeError: Skein\reshape(): Argument #2 ($shape) must be a list of ints and 0-d integer tensors, string given
ValueError: permute_dims(): 1 axes given for 2 dimensions
ValueError: permute_dims(): the axes are not a permutation
ValueError: permute_dims(): the axes are not a permutation
TypeError: Skein\permute_dims(): Argument #2 ($axes) must be a list of ints, float given in $axes
ValueError: Cannot broadcast a tensor of shape [2, 3] to [3]
ValueError: Cannot broadcast a tensor of shape [2, 3] to [4, 3]
ValueError: Cannot broadcast a tensor of shape [2, 3] to [3, 3]
ValueError: Skein\broadcast_to(): Argument #2 ($shape) must not contain -1
ValueError: slice(): 3 ranges for a tensor of 2 dimensions
ValueError: Skein\slice(): Argument #2 ($ranges) the step cannot be zero
TypeError: Skein\slice(): Argument #2 ($ranges) start and stop must be int, null or a 0-d integer tensor, string given
TypeError: Skein\slice(): Argument #2 ($ranges) must be a list of [start, stop, step] arrays (up to three entries each)
TypeError: Skein\slice(): Argument #2 ($ranges) must be a list of [start, stop, step] arrays (up to three entries each)
ValueError: Skein\slice(): Argument #2 ($ranges) a dynamic start or stop must be a 0-d tensor
TypeError: Skein\slice(): Argument #2 ($ranges) a dynamic start or stop must be an integer tensor, Float32 given
TypeError: Skein\slice(): Argument #2 ($ranges) the step must be an int or null
ValueError: pad(): 1 width pairs for a tensor of 2 dimensions
ValueError: Skein\pad(): Argument #2 ($widths) widths must be non-negative ints
TypeError: Skein\pad(): Argument #2 ($widths) must be a list of [before, after] pairs
TypeError: Skein\pad(): Argument #3 ($value) the float value does not fit a Int32 tensor; use cast()
TypeError: Skein\pad(): Argument #3 ($value) a bool tensor can only hold bool values
ValueError: Skein\flip(): Argument #2 ($axis) axis 2 is out of bounds for a tensor of 2 dimensions
ValueError: Skein\flip(): Argument #2 ($axis) contains axis 0 twice
TypeError: Skein\flip(): Argument #2 ($axis) must be of type int|array|null, string given
ValueError: update_slice(): the region does not fit axis 1 (length 3)
ValueError: update_slice(): the region does not fit axis 0 (length 2)
TypeError: update_slice(): the values are Int32 but the tensor is Float32; cast() the values to Float32
ValueError: update_slice(): the values have 1 dimensions but the tensor has 2
ValueError: update_slice(): 1 start positions for a tensor of 2 dimensions
ValueError: Skein\update_slice(): Argument #3 ($start) positions must not be negative
Skein\Expression
TypeError: neg() is not defined for Bool; cast() it to a number first (cast($x, DType::Int8))
TypeError: exp() is not defined for Int32; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: log() is not defined for Bool; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: sqrt() is not defined for Bool; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: Skein\add(): Argument #2 ($b) must be of type Buffers\Tensor|Skein\Expression|int|float|bool, string given
TypeError: Skein\add(): Argument #2 ($b) must be of type Buffers\Tensor|Skein\Expression|int|float|bool, null given
TypeError: Skein\add(): Argument #2 ($b) must be of type Buffers\Tensor|Skein\Expression|int|float|bool, array given
TypeError: Skein\add(): Argument #2 ($b) must be of type Buffers\Tensor|Skein\Expression|int|float|bool, stdClass given
ArgumentCountError: Skein\add() expects exactly 2 arguments, 1 given
ArgumentCountError: Skein\neg() expects exactly 1 argument, 0 given
ArgumentCountError: Skein\add() expects exactly 2 arguments, 3 given
TypeError: Skein\cast(): Argument #2 ($dtype) must be of type Buffers\DType, string given
ArgumentCountError: Skein\cast() expects exactly 2 arguments, 1 given
TypeError: where(): the condition must be bool, got Float32; compare it first, e.g. less(0, $c), or cast($c, DType::Bool)
TypeError: bitwise_and() needs integer or bool operands, got Float32; cast() them to an integer type (cast($x, DType::Int64))
Skein\Expression
TypeError: floor_divide() is not defined for complex operands; use div() and the real or imaginary parts instead
TypeError: maximum() is not defined for Complex64 operands: they have no order
TypeError: less() is not defined for Complex64 operands: they have no order
TypeError: Cannot promote UInt64 and Int8: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type
TypeError: Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
TypeError: Cannot promote Float8E4M3 and Float8E5M2: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
TypeError: Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
"Float32"
Error: Skein\Expression cannot be instantiated: use the functions of the Skein namespace, new Skein\Input(), or a class that extends it (a layer)
Error: Trying to clone an uncloneable object of class Skein\Expression
Exception: Serialization of 'Skein\Expression' is not allowed
Error: Cannot create dynamic property Skein\Input::$undefined
ValueError: Skein\Input::__construct(): Argument #1 ($name) must not be empty
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must have at most 8 dimensions
ArgumentCountError: Skein\Input::__construct() expects at least 1 argument, 0 given
Error: Input is already constructed
Error: Property Skein\Expression::$op is read-only
Error: Property Skein\Expression::$operands is read-only
Error: Property Skein\Expression::$attributes is read-only
Error: Property Skein\Expression::$dtype is read-only
Error: Property Skein\Expression::$shape is read-only
Error: Property Skein\Expression::$ndim is read-only
Error: Property Skein\Expression::$name is read-only
Error: Cannot unset hooked property Skein\Expression::$op
Error: An Expression is immutable; use Skein\update_slice() to build a modified copy
Error: An Expression is immutable; elements cannot be removed
Error: An Expression is immutable; use Skein\update_slice() to build a modified copy
TypeError: An Expression is indexed by an int along its first axis, string given
TypeError: An Expression is indexed by an int along its first axis, float given
ValueError: Index 5 is out of range for an axis of length 2
ValueError: Index -1 is out of range for an axis of length 2
truefalse
