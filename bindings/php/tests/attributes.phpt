--TEST--
Expression properties for every operation: op, dtype, shape, attributes, operands
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Graph, Op};
use function Skein\{reshape, permute_dims, broadcast_to, slice, pad, flip, update_slice, neg, exp, log, sqrt, sin, reciprocal, add, sub, mul, div, pow, maximum, less, equal, floor_divide, remainder, bitwise_and, bitwise_or, bitwise_xor, bitwise_left_shift, bitwise_right_shift, where, cast, sum, max, prod, matmul, take, full, arange, contiguous};

$x = new Input('x', DType::Float32, [2, 3]);
$i = new Input('i', DType::Int32, [2, 3]);
$b = new Input('b', DType::Bool, [2, 3]);
$p = new Input('p', DType::Int64, []);
function enc($v) { return is_array($v) ? array_map('enc', $v) : ($v instanceof Expression ? '<' . ($v->name ?? $v->op->name) . '>' : $v); }
function show(Expression $e): void {
    echo str_pad($e->op->name, 18), str_pad($e->op->value, 20), str_pad($e->dtype?->name ?? 'null', 9), str_pad(shape($e), 8), json_encode(enc($e->attributes), JSON_PRESERVE_ZERO_FRACTION), ' ', count($e->operands), "\n";
}
$u = new Input('u', DType::Float32, [null, 3]);
foreach ([
    reshape($x, [3, -1]), permute_dims($x, [-1, 0]), broadcast_to($x, [4, 2, 3]), slice($x, [[1, null], [0, 3, 2]]), slice($x, [[$p, null, -1]]),
    pad($x, [[1, 0], [0, 2]], 1.5), pad($i, [[1, 0], [0, 2]], 7), pad($b, [[1, 0], [0, 2]], true), flip($x, [1]), flip($x), update_slice($x, slice($x, [[0, 1]]), [0, $p]), update_slice($x, slice($x, [[0, 1]]), [1, 0]),
    neg($x), exp($x), log($x), sqrt($x), sin($x), reciprocal($x), add($x, $x), add($x, 2), sub($i, 1.5), mul($x, $x), div($i, $i), pow($x, 2), maximum($x, $x), less($x, 1), equal($i, 1),
    floor_divide($i, 2), remainder($i, 2), bitwise_and($i, $i), bitwise_or($b, $b), bitwise_xor($i, 1), bitwise_left_shift($i, 1), bitwise_right_shift($i, 1), where($b, $x, 0.0), cast($x, DType::Int8),
    sum($x), sum($i, 1), max($x, [0, 1], true), prod($b, -1), matmul($x, permute_dims($x, [1, 0])), take($x, $i, -1), full([2, 2], 1.5), full([1], 3, DType::UInt8), full([1], true),
    arange(5), arange(1, 4, 1, DType::Float32), arange(0.5, 2.0, 0.5), contiguous($x), $u->shape[0], $x[1], $x,
] as $e) show($e);
echo json_encode(array_map(fn($o) => $o->name, [$x, $i])), "\n";
// operands are the same objects, scalars are Constants with their dtype
$e = add($x, 2);
echo $e->operands[0] === $x ? 'same' : 'copy', ' ', $e->operands[1]->op->name, ' ', $e->operands[1]->dtype->name, ' ', json_encode($e->operands[1]->attributes), ' ', json_encode($e->operands[1]->operands), "\n";
$t = T(DType::Float32, [2, 3]);
$e = add($x, $t);
echo $e->operands[1] === $t ? 'the tensor itself' : 'copy', "\n";
// the dtype of constants: weak ones have none until the other operand is known
$w = new Input('w');
$e = add($w, 2.5);
echo var_export($e->dtype, true), ' ', var_export($e->operands[1]->dtype, true), ' ', json_encode($e->operands[1]->attributes), "\n";
--EXPECT--
Reshape           reshape             Float32  [3,2]   {"shape":[3,-1]} 1
PermuteDims       permute_dims        Float32  [3,2]   {"axes":[1,0]} 1
BroadcastTo       broadcast_to        Float32  [4,2,3] {"shape":[4,2,3]} 1
Slice             slice               Float32  [1,2]   {"ranges":[[1,null,1],[0,3,2]]} 1
Slice             slice               Float32  [?,3]   {"ranges":[["<p>",null,-1]]} 2
Pad               pad                 Float32  [3,5]   {"widths":[[1,0],[0,2]],"value":1.5} 1
Pad               pad                 Int32    [3,5]   {"widths":[[1,0],[0,2]],"value":7} 1
Pad               pad                 Bool     [3,5]   {"widths":[[1,0],[0,2]],"value":true} 1
Flip              flip                Float32  [2,3]   {"axes":[1]} 1
Flip              flip                Float32  [2,3]   {"axes":[0,1]} 1
UpdateSlice       update_slice        Float32  [2,3]   {"start":[0,"<p>"]} 3
UpdateSlice       update_slice        Float32  [2,3]   {"start":[1,0]} 2
Neg               neg                 Float32  [2,3]   [] 1
Exp               exp                 Float32  [2,3]   [] 1
Log               log                 Float32  [2,3]   [] 1
Sqrt              sqrt                Float32  [2,3]   [] 1
Sin               sin                 Float32  [2,3]   [] 1
Reciprocal        reciprocal          Float32  [2,3]   [] 1
Add               add                 Float32  [2,3]   [] 2
Add               add                 Float32  [2,3]   [] 2
Sub               sub                 Float64  [2,3]   [] 2
Mul               mul                 Float32  [2,3]   [] 2
Div               div                 Float64  [2,3]   [] 2
Pow               pow                 Float32  [2,3]   [] 2
Maximum           maximum             Float32  [2,3]   [] 2
Less              less                Bool     [2,3]   [] 2
Equal             equal               Bool     [2,3]   [] 2
FloorDivide       floor_divide        Int32    [2,3]   [] 2
Remainder         remainder           Int32    [2,3]   [] 2
BitwiseAnd        bitwise_and         Int32    [2,3]   [] 2
BitwiseOr         bitwise_or          Bool     [2,3]   [] 2
BitwiseXor        bitwise_xor         Int32    [2,3]   [] 2
BitwiseLeftShift  bitwise_left_shift  Int32    [2,3]   [] 2
BitwiseRightShift bitwise_right_shift Int32    [2,3]   [] 2
Where             where               Float32  [2,3]   [] 3
Cast              cast                Int8     [2,3]   {"dtype":"int8"} 1
Sum               sum                 Float32  []      {"axis":null,"keepdims":false} 1
Sum               sum                 Int64    [2]     {"axis":[1],"keepdims":false} 1
Max               max                 Float32  [1,1]   {"axis":[0,1],"keepdims":true} 1
Prod              prod                Int64    [2]     {"axis":[1],"keepdims":false} 1
Matmul            matmul              Float32  [2,2]   [] 2
Take              take                Float32  [2,2,3] {"axis":1} 2
Full              full                Float64  [2,2]   {"shape":[2,2],"value":1.5} 0
Full              full                UInt8    [1]     {"shape":[1],"value":3} 0
Full              full                Bool     [1]     {"shape":[1],"value":true} 0
Arange            arange              Int64    [5]     {"start":0,"stop":5,"step":1} 0
Arange            arange              Float32  [3]     {"start":1.0,"stop":4.0,"step":1.0} 0
Arange            arange              Float64  [3]     {"start":0.5,"stop":2.0,"step":0.5} 0
Contiguous        contiguous          Float32  [2,3]   [] 1
Dim               dim                 Int64    []      {"axis":0} 1
Take              take                Float32  [3]     {"axis":0} 2
Input             input               Float32  [2,3]   [] 0
["x","i"]
same Constant Float32 {"value":2} []
the tensor itself
NULL NULL {"value":2.5}
