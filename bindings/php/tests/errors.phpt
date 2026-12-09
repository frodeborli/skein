--TEST--
Errors on the line that builds the expression; closed classes and read-only properties
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op, Add, BitwiseAnd, BitwiseLeftShift, BroadcastTo, Cast, Exp, Flip, FloorDivide, Less, Log, Maximum, Neg, Pad, Permute, Reshape, Slice, Sqrt, UpdateSlice, Where};

// errors surface on the line that builds the expression (dtype and shape are inferred immediately)
$x = T(DType::Float32, [2, 3]);
$i = T(DType::Int32, [2, 3]);
echo E(fn() => new Reshape($x, [4])), "\n", E(fn() => new Reshape($x, [-1, -1])), "\n", E(fn() => new Reshape($x, [-1, 4])), "\n", E(fn() => new Reshape($x, [-2])), "\n", E(fn() => new Reshape($x, [1, 2, 3, 1, 1, 1, 1, 1, 1])), "\n", E(fn() => new Reshape($x, ['a'])), "\n";
echo E(fn() => new Permute($x, [0])), "\n", E(fn() => new Permute($x, [0, 0])), "\n", E(fn() => new Permute($x, [0, 2])), "\n", E(fn() => new Permute($x, [1.5, 0])), "\n";
echo E(fn() => new BroadcastTo($x, [3])), "\n", E(fn() => new BroadcastTo($x, [4, 3])), "\n", E(fn() => new BroadcastTo($x, [3, 3])), "\n", E(fn() => new BroadcastTo($x, [-1])), "\n";
echo E(fn() => new Slice($x, [[0, 1], [0, 1], [0, 1]])), "\n", E(fn() => new Slice($x, [[0, 1, 0]])), "\n", E(fn() => new Slice($x, [[0, 'a']])), "\n", E(fn() => new Slice($x, [0])), "\n", E(fn() => new Slice($x, [[0, 1, 2, 3]])), "\n", E(fn() => new Slice($x, [[T(DType::Int32, [2]), 1]])), "\n", E(fn() => new Slice($x, [[T(DType::Float32, []), 1]])), "\n", E(fn() => new Slice($x, [[0, 1, 1.5]])), "\n";
echo E(fn() => new Pad($x, [[1, 1]])), "\n", E(fn() => new Pad($x, [[1, 1], [-1, 0]])), "\n", E(fn() => new Pad($x, [[1], [1, 1]])), "\n", E(fn() => new Pad($i, [[1, 1], [0, 0]], 1.5)), "\n", E(fn() => new Pad(T(DType::Bool, [1]), [[1, 1]], 1)), "\n";
echo E(fn() => new Flip($x, 2)), "\n", E(fn() => new Flip($x, [0, 0])), "\n", E(fn() => new Flip($x, 'a')), "\n";
echo E(fn() => new UpdateSlice($x, T(DType::Float32, [1, 4]), [0, 0])), "\n", E(fn() => new UpdateSlice($x, T(DType::Float32, [1, 1]), [2, 0])), "\n", E(fn() => new UpdateSlice($x, $i, [0, 0])), "\n", E(fn() => new UpdateSlice($x, T(DType::Float32, [2]), [0, 0])), "\n", E(fn() => new UpdateSlice($x, T(DType::Float32, [1, 1]), [0])), "\n", E(fn() => new UpdateSlice($x, T(DType::Float32, [1, 1]), [-1, 0])), "\n", E(fn() => new UpdateSlice($x, 1.0, [0, 0])), "\n";
echo E(fn() => new Neg(T(DType::Bool, [1]))), "\n", E(fn() => new Exp($i)), "\n", E(fn() => new Log(true)), "\n", E(fn() => new Sqrt(T(DType::Bool, [1]))), "\n";
echo E(fn() => new Add($x, 'a')), "\n", E(fn() => new Add($x, null)), "\n", E(fn() => new Add($x, [1])), "\n", E(fn() => new Add($x, new stdClass)), "\n", E(fn() => new Add($x)), "\n", E(fn() => new Neg()), "\n", E(fn() => new Add($x, $x, $x)), "\n";
echo E(fn() => new Cast($x, 'float32')), "\n", E(fn() => new Cast($x)), "\n", E(fn() => new Where($x, $x, $x)), "\n";
echo E(fn() => new BitwiseAnd($x, $x)), "\n", E(fn() => new BitwiseLeftShift(T(DType::Bool, [1]), 1)), "\n", E(fn() => new FloorDivide(T(DType::Complex64, [1]), 1)), "\n", E(fn() => new Maximum(T(DType::Complex64, [1]), 1)), "\n", E(fn() => new Less(T(DType::Complex64, [1]), 1)), "\n";
echo E(fn() => new Add(T(DType::UInt64, [1]), T(DType::Int8, [1]))), "\n", E(fn() => new Add(T(DType::Float16, [1]), T(DType::BFloat16, [1]))), "\n", E(fn() => new Add(T(DType::Float8E4M3, [1]), T(DType::Float8E5M2, [1]))), "\n", E(fn() => new Add(T(DType::Complex32, [1]), T(DType::BFloat16, [1]))), "\n", E(fn() => (new Add(T(DType::Float8E5M2, [1]), T(DType::Float32, [1])))->dtype->name), "\n";
// a Tensor of another extension's class is not an operand; closed classes
echo E(fn() => new Expression()), "\n", E(fn() => clone new Add($x, $x)), "\n", E(fn() => serialize(new Add($x, $x))), "\n", E(function () { $o = new Input('a'); $o->undefined = 1; }), "\n", E(fn() => new Input('')), "\n", E(fn() => new Input('a', null, [1, -1])), "\n", E(fn() => new Input('a', null, [1.5])), "\n", E(fn() => new Input('a', null, [1, 2, 3, 4, 5, 6, 7, 8, 9])), "\n", E(fn() => new Input()), "\n";
$in = new Input('a');
echo E(fn() => $in->__construct('b')), "\n";
// read-only properties
$e = new Add($x, 1);
foreach (['op', 'operands', 'attributes', 'dtype', 'shape', 'ndim', 'name'] as $p) echo E(function () use ($e, $p) { $e->$p = 1; }), "\n";
echo str_replace("hooked property", "property", E(function () use ($e) { unset($e->op); })), "\n";   // (PHP 8.3 has no hooks: "Cannot unset property")
echo E(function () use ($e) { $e[0] = 1; }), "\n", E(function () use ($e) { unset($e[0]); }), "\n", E(function () use ($e) { $e[] = 1; }), "\n", E(fn() => $e['a']), "\n", E(fn() => $e[1.5]), "\n", E(fn() => $e[5]), "\n", E(fn() => $e[-1]), "\n", var_export(isset($e[0]), true), var_export(isset($e['a']), true), "\n";
--EXPECT--
ValueError: Cannot reshape a tensor of shape [2, 3] into [4]
ValueError: Skein\Reshape::__construct(): Argument #2 ($shape) can contain at most one -1
ValueError: Cannot reshape a tensor of shape [2, 3] (6 elements) into the requested shape with one inferred dimension
ValueError: Skein\Reshape::__construct(): Argument #2 ($shape) must not contain -2
ValueError: Skein\Reshape::__construct(): Argument #2 ($shape) must have at most 8 entries
TypeError: Skein\Reshape::__construct(): Argument #2 ($shape) must be a list of ints and 0-d integer tensors, string given
ValueError: permute(): 1 axes given for 2 dimensions
ValueError: permute(): the axes are not a permutation
ValueError: permute(): the axes are not a permutation
TypeError: Skein\Permute::__construct(): Argument #2 ($axes) must be a list of ints, float given in $axes
ValueError: Cannot broadcast a tensor of shape [2, 3] to [3]
ValueError: Cannot broadcast a tensor of shape [2, 3] to [4, 3]
ValueError: Cannot broadcast a tensor of shape [2, 3] to [3, 3]
ValueError: Skein\BroadcastTo::__construct(): Argument #2 ($shape) must not contain -1
ValueError: slice(): 3 ranges for a tensor of 2 dimensions
ValueError: Skein\Slice::__construct(): Argument #2 ($ranges) the step cannot be zero
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) start and stop must be int, null or a 0-d integer tensor, string given
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) must be a list of [start, stop, step] arrays (up to three entries each)
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) must be a list of [start, stop, step] arrays (up to three entries each)
ValueError: Skein\Slice::__construct(): Argument #2 ($ranges) a dynamic start or stop must be a 0-d tensor
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) a dynamic start or stop must be an integer tensor, Float32 given
TypeError: Skein\Slice::__construct(): Argument #2 ($ranges) the step must be an int or null
ValueError: pad(): 1 width pairs for a tensor of 2 dimensions
ValueError: Skein\Pad::__construct(): Argument #2 ($widths) widths must be non-negative ints
TypeError: Skein\Pad::__construct(): Argument #2 ($widths) must be a list of [before, after] pairs
TypeError: Skein\Pad::__construct(): Argument #3 ($value) the float value does not fit a Int32 tensor; use a Skein\Cast
TypeError: Skein\Pad::__construct(): Argument #3 ($value) a bool tensor can only hold bool values
ValueError: Skein\Flip::__construct(): Argument #2 ($axis) axis 2 is out of bounds for a tensor of 2 dimensions
ValueError: Skein\Flip::__construct(): Argument #2 ($axis) contains axis 0 twice
TypeError: Skein\Flip::__construct(): Argument #2 ($axis) must be of type array|int|null, string given
ValueError: update_slice(): the region does not fit axis 1 (length 3)
ValueError: update_slice(): the region does not fit axis 0 (length 2)
TypeError: update_slice(): the values are Int32 but the tensor is Float32; cast() the values to Float32
ValueError: update_slice(): the values have 1 dimensions but the tensor has 2
ValueError: update_slice(): 1 start positions for a tensor of 2 dimensions
ValueError: Skein\UpdateSlice::__construct(): Argument #3 ($start) positions must not be negative
Skein\UpdateSlice
TypeError: neg() is not defined for Bool; cast() it to a number first (cast($x, DType::Int8))
TypeError: exp() is not defined for Int32; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: log() is not defined for Bool; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: sqrt() is not defined for Bool; cast() it to a floating point type first (cast($x, DType::Float32))
Skein\Add
Skein\Add
TypeError: Skein\Add::__construct(): Argument #2 ($b) must be of type Buffers\TensorAggregate|string|int|float|bool|null, array given
TypeError: Skein\Add::__construct(): Argument #2 ($b) must be of type Buffers\TensorAggregate|string|int|float|bool|null, stdClass given
ArgumentCountError: Skein\Add::__construct() expects exactly 2 arguments, 1 given
ArgumentCountError: Skein\Neg::__construct() expects exactly 1 argument, 0 given
ArgumentCountError: Skein\Add::__construct() expects exactly 2 arguments, 3 given
ValueError: Skein\Cast::__construct(): Argument #2 ($dtype) must be a Buffers\DType or 'q8_1' (the one block format Skein quantises into)
ArgumentCountError: Skein\Cast::__construct() expects exactly 2 arguments, 1 given
TypeError: where(): the condition must be bool, got Float32; compare it first, e.g. less(0, $c), or cast($c, DType::Bool)
TypeError: bitwise_and() needs integer or bool operands, got Float32; cast() them to an integer type (cast($x, DType::Int64))
Skein\BitwiseLeftShift
TypeError: floor_divide() is not defined for complex operands; use div() and the real or imaginary parts instead
TypeError: maximum() is not defined for Complex64 operands: they have no order
TypeError: less() is not defined for Complex64 operands: they have no order
TypeError: Cannot promote UInt64 and Int8: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type
TypeError: Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
TypeError: Cannot promote Float8E4M3 and Float8E5M2: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
TypeError: Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
"Float32"
Error: Cannot instantiate abstract class Skein\Expression
Error: Trying to clone an uncloneable object of class Skein\Add
Exception: Serialization of 'Skein\Add' is not allowed
Error: Cannot create dynamic property Skein\Input::$undefined
ValueError: Skein\Input::__construct(): Argument #1 ($name) must be a hole name: an identifier ([A-Za-z_][A-Za-z0-9_]*) or a dotted path that starts with one (layers.0.weight, layers.*.weight); "" is not one
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must contain non-negative ints, nulls and names (strings) of symbolic dimensions
ValueError: Skein\Input::__construct(): Argument #3 ($shape) must have at most 8 dimensions: Skein supports up to 8 dimensions; reshape first
Skein\Input
Error: Input is already constructed
Error: Property Skein\Add::$op is read-only
Error: Property Skein\Add::$operands is read-only
Error: Property Skein\Add::$attributes is read-only
Error: Property Skein\Add::$dtype is read-only
Error: Property Skein\Add::$shape is read-only
Error: Property Skein\Add::$ndim is read-only
Error: Property Skein\Add::$name is read-only
Error: Cannot unset property Skein\Add::$op
Error: An Expression is immutable; use Skein\UpdateSlice to build a modified copy (x[mask] = v: Skein\MaskedScatter, or Skein\Where for a scalar v)
Error: An Expression is immutable; elements cannot be removed
Error: An Expression is immutable; use Skein\UpdateSlice to build a modified copy (x[mask] = v: Skein\MaskedScatter, or Skein\Where for a scalar v)
TypeError: An Expression is indexed by an int along its first axis, or by a Bool mask (Skein\MaskedSelect), string given
TypeError: An Expression is indexed by an int along its first axis, or by a Bool mask (Skein\MaskedSelect), float given
ValueError: Index 5 is out of range for an axis of length 2
ValueError: Index -1 is out of range for an axis of length 2
truefalse
