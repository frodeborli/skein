--TEST--
C ABI: the operation registry (sk_op_lookup, sk_op_describe) and the promotion table (sk_dtype_promote)
--SKIPIF--
<?php if (!extension_loaded('skein_test')) die('skip needs the skein_test extension'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../../helpers.inc';
use Buffers\DType;
use Skein\Op;

// every case of Skein\Op is an operation of the registry, under its backing value
foreach (Op::cases() as $case) {
    $d = bgt_op_info($case->value);
    if (!$d || $d['name'] !== $case->value) echo "missing: {$case->value}\n";
}
echo count(Op::cases()), ' ', var_export(bgt_op_info('nope'), true), "\n";
foreach (['reshape', 'slice', 'add', 'where', 'take', 'scatter_add', 'shape_of', 'full', 'input', 'topk', 'tensor'] as $n) {
    $d = bgt_op_info($n);
    echo "$n {$d['kind']} (", implode(', ', $d['operands']), ') [', implode(', ', $d['attributes']), "] {$d['outputs']} {$d['onnx']} / {$d['stablehlo']}\n";
}
echo bgt_promote(DType::Int32, DType::Float32)->name, ' ', bgt_promote(DType::UInt8, DType::Int8)->name, ' ', bgt_promote(DType::Complex64, DType::Float64)->name, "\n";
echo bgt_promote(DType::UInt64, DType::Int8), "\n";
echo bgt_promote(DType::Float16, DType::BFloat16), "\n";
--EXPECT--
87 NULL
reshape primitive (x) [shape] 1 Reshape / stablehlo.reshape
slice primitive (x) [start, stop, step, omit] 1 Slice / stablehlo.slice
add primitive (a, b) [] 1 Add / stablehlo.add
where primitive (cond, a, b) [] 1 Where / stablehlo.select
take primitive (x, indices) [axis] 1 Gather / stablehlo.gather
scatter_add primitive (x, indices, updates) [axis] 1 ScatterElements add / stablehlo.scatter add
shape_of primitive (x) [] 1 Shape / stablehlo.get_dimension_size
full primitive () [shape, value, dtype] 1 ConstantOfShape / stablehlo.broadcast_in_dim
input pseudo () [] 1  / 
topk named (x) [k, axis, largest] 2 TopK / chlo.top_k
tensor pseudo () [] 1  / 
Float32 Int16 Complex128
Cannot promote UInt64 and Int8: no integer type holds both; cast() both to Float64 (cast($x, DType::Float64)), or one of them to the other's type
Cannot promote Float16 and BFloat16: two different low-precision types need an explicit cast(); cast() one operand to the other's type, or both to Float32 (cast($x, DType::Float32))
