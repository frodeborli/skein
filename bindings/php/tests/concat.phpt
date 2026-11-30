--TEST--
concat: promotion, axes, shapes, symbolic dimensions, errors; cos, tanh, erf and sigmoid
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use Skein\{Cast, Concat, Cos, Erf, Sigmoid, Tanh};

$a = T(DType::Int8, [2, 2], [1, 2, 3, 4]);
$b = T(DType::Int32, [1, 2], [9, 8]);
echo C(new Concat([$a, $b])), C(new Concat([$a, T(DType::Int8, [2, 1], [7, 8])], -1)), C(new Concat([T(DType::Float32, [1], [0.5]), T(DType::Int64, [2], [1, 2]), T(DType::Bool, [1], [true])])), "\n";
echo C(new Concat([$a])), C(new Concat([$a, T(DType::Int8, [0, 2])])), C(new Concat([$a, $a, $a], 1)), "\n";
// one node, the dtype of the promotion, the shape of the sum
$c = new Concat([$a, $b]);
echo $c->op->name, ' ', $c->dtype->name, shape($c), ' ', json_encode($c->attributes), ' ', count($c->operands), "\n";
// unknown and symbolic dimensions
$x = new Input('x', DType::Float32, [null, 2]);
$y = new Input('y', DType::Float32, [3, 2]);
echo shape(new Concat([$x, $y])), shape(new Concat([$y, $y], 0)), shape(new Concat([$x, $x], 1)), shape(new Concat([$y, $x], -2)), "\n";
$g = new Graph(['z' => new Concat([$x, $y, $x])]);
echo json_encode($g->compute(['x' => T(DType::Float32, [1, 2], [1, 2]), 'y' => T(DType::Float32, [3, 2], [3, 4, 5, 6, 7, 8])])[0]->jsonSerialize()), "\n";
echo E(fn() => $g->compute(['x' => T(DType::Float32, [1, 3]), 'y' => T(DType::Float32, [3, 2])])), "\n";
// 64 operands
echo shape(new Concat(array_fill(0, 64, $y))), E(fn() => new Concat(array_fill(0, 65, $y))), "\n";
// errors
echo E(fn() => new Concat([])), "\n", E(fn() => new Concat([$a, T(DType::Int8, [3, 1])], 1)), "\n", E(fn() => new Concat([$a, T(DType::Int8, [2])])), "\n", E(fn() => new Concat([$a, 3])), "\n";
echo E(fn() => new Concat([T(DType::Int8, [], [1])])), "\n", E(fn() => new Concat([$a], 2)), "\n", E(fn() => new Concat([$a, T(DType::Bool, [2, 2])], -3)), "\n", E(fn() => new Concat([$a, T(DType::UInt64, [2, 2])])), "\n";
// an empty operand with a wrong shape is an error when it is only known when computing
$e = new Input('e', DType::Float32, [null, null]);
echo E(fn() => (new Concat([$e, T(DType::Float32, [2, 2])]))->compute(['e' => T(DType::Float32, [0, 5])])), "\n";

// cos, tanh, erf, sigmoid: floating point only
$f = T(DType::Float32, [5], [-2.0, 0.0, 0.5, 30.0, -30.0]);
$ref = new Skein\Project(backend: 'reference');   // (the default project's device computes them its way: within 1e-5 of the reference, absolute or relative (ggml-cuda's fast cos is 4e-6 off near pi/2); the reference's printed)
foreach ([new Cos($f), new Tanh($f), new Erf($f), new Sigmoid($f)] as $op) echo SN($op->compute(), $ref->compute($op), 1e-5, 1e-5);
echo "\n";
echo C(new Cos(T(DType::Float16, [2], [0.0, 1.0]))), C(new Erf(T(DType::BFloat16, [2], [0.5, -1.0]))), C(new Sigmoid(T(DType::Float64, [2], [0.0, 800.0]))), C(new Tanh(T(DType::Float64, [2], [NAN, -INF]))), "\n";
echo E(fn() => new Cos(T(DType::Int32, [1]))), "\n", E(fn() => new Erf(T(DType::Complex64, [1]))), "\n", E(fn() => new Sigmoid(T(DType::Bool, [1]))), "\n";
echo (new Cos($x))->op->name, (new Tanh($x))->dtype->name, ' ', json_encode((new Erf($f))->attributes), "\n";
--EXPECT--
Int32[[1,2],[3,4],[9,8]]Int8[[1,2,7],[3,4,8]]Float32[0.5,1.0,2.0,1.0]
Int8[[1,2],[3,4]]Int8[[1,2],[3,4]]Int8[[1,2,1,2,1,2],[3,4,3,4,3,4]]
Concat Int32[3,2] [] 2
[?,2][6,2][?,4][?,2]
[[1,2],[3,4],[5,6],[7,8],[1,2]]
ValueError: Input 'x' must have shape [?, 2], got [1, 3]
[192,2]ValueError: Skein\Concat::__construct(): Argument #1 ($tensors) can contain at most 64 tensors
ValueError: Skein\Concat::__construct(): Argument #1 ($tensors) must contain at least one tensor
ValueError: concat(): the dimensions other than axis 1 must agree, but dimension 0 is 2 and 3
ValueError: concat(): all tensors must have the same number of dimensions, got 2 and 1
TypeError: Skein\Concat::__construct(): Argument #1 ($tensors) must be a list of Tensors or Expressions, int given
ValueError: Skein\Concat::__construct(): Argument #1 ($tensors) must not contain a 0-d tensor: reshape it first (Skein\Reshape)
ValueError: Skein\Concat::__construct(): Argument #2 ($axis) is out of bounds for tensors of 2 dimensions
ValueError: Skein\Concat::__construct(): Argument #2 ($axis) is out of bounds for tensors of 2 dimensions
TypeError: Cannot promote Int8 and UInt64: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type
ValueError: concat(): the dimensions other than axis 0 must agree, but dimension 1 is 5 and 2
Float32[-0.416146844625473,1.0,0.8775825500488281,0.15425145626068115,0.15425145626068115]Float32[-0.9640275835990906,0.0,0.46211716532707214,1.0,-1.0]Float32[-0.9953222870826721,0.0,0.5204998850822449,1.0,-1.0]Float32[0.11920291930437088,0.5,0.622459352016449,1.0,9.357622912219837e-14]
Float16[1.0,0.54052734375]BFloat16[0.51953125,-0.84375]Float64[0.5,1.0]Float64["NaN",-1.0]
TypeError: cos() is not defined for Int32; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: erf() is not defined for Complex64; cast() it to a floating point type first (cast($x, DType::Float32))
TypeError: sigmoid() is not defined for Bool; cast() it to a floating point type first (cast($x, DType::Float32))
CosFloat32 []
