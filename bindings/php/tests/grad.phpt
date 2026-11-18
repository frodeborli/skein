--TEST--
grad(): the contract (keys, seeds, dtypes, what has no gradient, casts, quantised weights, errors) and each operation's documented rule
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
require __DIR__ . '/grad.inc';
use Buffers\{Buffer, DType};
use Skein\Input;
use function Skein\{grad, op_schema};
use Skein\{Cast, Exp, FloorDivide, Less, MatMul, Mul, Permute, Quantized, RmsNorm, Sum, Take, Where};

function G($e, array $in): string { return S(gfd_compute($e, $in)); }   /* (a gradient need not read every input) */
$x = new Input('x', DType::Float64, [3]);
$xv = ['x' => T(DType::Float64, [3], [0.5, -1.0, 2.0])];
// the keys are kept; the seed scales; a value y does not depend on gets zeros
$w = T(DType::Float64, [3], [1, 2, 3]);
$g = grad(new Sum(new Mul($x, $x)), ['a' => $x, 7 => $w]);
echo json_encode(array_keys($g)), ' ', G($g['a'], $xv), ' ', G($g[7], $xv), "\n";
echo G(grad(new Mul($x, 3.0), [$x], T(DType::Float64, [3], [1, 10, 100]))[0], $xv), "\n";
echo G(grad(new Sum(new Exp($w)), [$x])[0], $xv), "\n";
// the gradient has the dtype of the value; Float32 values
$x32 = new Input('x', DType::Float32, [3]);
$g = grad(new Sum(new Cast($x32, DType::Float64) * 2.0), [$x32])[0];
echo $g->dtype->name, ' ', G($g, ['x' => T(DType::Float32, [3], [1, 2, 3])]), "\n";
// comparisons, integer arithmetic, indices pass no gradient: where's condition, take's indices, topk's indices, floor_divide
$y = new Sum(new Where(new Less($x, 0.0), 1.0, 2.0)) + new Sum(new Cast((new Skein\Topk($x, 2))->indices, DType::Float64)) + new Sum(new Cast(new FloorDivide(new Cast($x, DType::Int64), 2), DType::Float64));
echo G(grad($y, [$x])[0], $xv), "\n";
echo G(grad(new Sum(new Take($w, new Cast(new Less($x, 1.0), DType::Int64))), [$x])[0], $xv), "\n";
// with respect to an intermediate value; through a named operation
$h = new Mul($x, 2.0);
$g = grad(new Sum(new RmsNorm($h)), [$h, $x]);
echo G($g[0], $xv), ' ', G($g[1], $xv), "\n";
// quantising to Q8_1 is straight-through; a block-quantised weight is frozen: no gradient to it, the activation's flows through its dequantisation
$x2 = new Input('x', DType::Float32, [1, 32]);
$xq = new Cast(new Cast($x2, 'q8_1'), DType::Float32);
$v2 = ['x' => T(DType::Float32, [1, 32], range(1, 32))];
echo G(grad(new Sum(new Mul($xq, 2.0)), [$x2])[0], $v2), "\n";
$blk = pack('v', 0x3800) . str_repeat(chr(2), 32);   /* q8_0: a Float16 scale (0.5), then 32 Int8 (2): every value 1.0 */
$W = new Quantized(Buffer::fromString($blk . $blk)->view(DType::UInt8, [68]), 'q8_0', [2, 32]);
$y = new Sum(new MatMul($x2, new Permute(new Cast($W, DType::Float32), [1, 0])));
echo G(grad($y, [$x2])[0], $v2), "\n";
echo E(fn() => grad($y, [$W])), "\n";
// errors
echo E(fn() => grad(new Sum(new Cast($x, DType::Int64)), [$x])), "\n";
echo E(fn() => grad(new Sum($x), [new Cast($x, DType::Int32)])), "\n";
echo E(fn() => grad(new Sum($x), [5])), "\n";
// with respect to a named operation's result
$r = new RmsNorm($x);
echo G(grad(new Sum($r) * 2.0, [$r])[0], []), "\n";
// every operation documents its rule
foreach (['reshape', 'slice', 'cast', 'take', 'max', 'less', 'topk', 'rms_norm', 'attention_kv', 'matmul_nbits'] as $op) echo "$op: ", op_schema($op)['gradient'], "\n";
--EXPECT--
["a",7] Float64[1.0,-2.0,4.0] Float64[0.0,0.0,0.0]
Float64[3.0,30.0,300.0]
Float64[0.0,0.0,0.0]
Float32 Float32[2.0,2.0,2.0]
Float64[0.0,0.0,0.0]
Float64[0.0,0.0,0.0]
Float64[0.32396953286650276,0.4859542723022976,0.16198479343070804] Float64[0.6479390657330055,0.9719085446045952,0.3239695868614161]
Float32[[2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0]]
Float32[[2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0,2.0]]
TypeError: grad(): no gradient with respect to a value of dtype Q8_0 (integer, Bool and block-quantised values have none)
TypeError: grad(): the value differentiated must be of a floating point dtype
TypeError: grad(): no gradient with respect to a value of dtype Int32 (integer, Bool and block-quantised values have none)
TypeError: Skein\grad(): Argument #2 ($wrt) must hold Skein\Expression or Buffers\Tensor values
Float64[2.0,2.0,2.0]
reshape: the gradient rearranged back
slice: placed back into zeros (other steps: scattered; their bounds static)
cast: float to float: cast back; to Q8_1: straight-through; from a block-quantised weight: none (frozen); integers, Bool: none
take: x: scatter_add into zeros (the indices: none)
max: split evenly over the positions of the maximum
less: none (not differentiable)
topk: scattered to the positions of the k values
rms_norm: rms_norm_grad with a weight (a backward kernel, or the gradient of the decomposition); without: the gradient of its decomposition
attention_kv: the gradient of its decomposition
matmul_nbits: x: through its decomposition; the 4-bit weight: none (frozen)
