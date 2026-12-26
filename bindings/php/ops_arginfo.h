/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: 09b06e2c5f30e69af272caee84f9dffa82abf0ea */

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Reshape___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Permute___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, axes, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_BroadcastTo___construct arginfo_class_Skein_Reshape___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Slice___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, ranges, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Pad___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, widths, IS_ARRAY, 0)
	ZEND_ARG_TYPE_MASK(0, value, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, "0")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Flip___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_MASK(0, axis, MAY_BE_ARRAY|MAY_BE_LONG|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_UpdateSlice___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, values, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, start, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Neg___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Exp___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Log___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Sqrt___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Sin___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Reciprocal___construct arginfo_class_Skein_Neg___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Add___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Sub___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Mul___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Div___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Pow___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Maximum___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Less___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Equal___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_FloorDivide___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Remainder___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_Fmod___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_BitwiseAnd___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_BitwiseOr___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_BitwiseXor___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_BitwiseLeftShift___construct arginfo_class_Skein_Add___construct

#define arginfo_class_Skein_BitwiseRightShift___construct arginfo_class_Skein_Add___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Where___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, cond, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Cast___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, dtype, Buffers\\DType, MAY_BE_STRING, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Sum___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_MASK(0, axis, MAY_BE_ARRAY|MAY_BE_LONG|MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, keepdims, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Max___construct arginfo_class_Skein_Sum___construct

#define arginfo_class_Skein_Prod___construct arginfo_class_Skein_Sum___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_MatMul___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, precision, Skein\\Precision, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Take___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Full___construct, 0, 0, 2)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
	ZEND_ARG_TYPE_MASK(0, value, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Arange___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, stop, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
	ZEND_ARG_OBJ_TYPE_MASK(0, step, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE, "1")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Contiguous___construct arginfo_class_Skein_Neg___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_ScatterAdd___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, updates, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_ShapeOf___construct arginfo_class_Skein_Neg___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Concat___construct, 0, 0, 1)
	ZEND_ARG_TYPE_INFO(0, tensors, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Cos___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Tanh___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Erf___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Sigmoid___construct arginfo_class_Skein_Neg___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Constant___construct, 0, 0, 1)
	ZEND_ARG_TYPE_MASK(0, value, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Dim___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, axis, IS_LONG, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_ScatterMax___construct arginfo_class_Skein_ScatterAdd___construct

#define arginfo_class_Skein_ScatterMin___construct arginfo_class_Skein_ScatterAdd___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Bitcast___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO(0, dtype, Buffers\\DType, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Real___construct arginfo_class_Skein_Neg___construct

#define arginfo_class_Skein_Imag___construct arginfo_class_Skein_Neg___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Complex___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, re, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, im, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_RmsNorm___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, weight, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-6")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, offset, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, castBeforeScale, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_LayerNorm___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, weight, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, bias, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-5")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Softmax___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "-1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Silu___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Gelu___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, approximate, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Softplus___construct arginfo_class_Skein_Silu___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Rope___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, positions, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, theta, IS_DOUBLE, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rotaryDim, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, interleaved, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scaling, IS_ARRAY, 0, "array()")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_RopeTables___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, cos, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, sin, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rotaryDim, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, interleaved, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Attention___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, masked, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, causal, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, softcap, IS_DOUBLE, 0, "0.0")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, sinks, Buffers\\TensorAggregate, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_AttentionKv___construct, 0, 0, 8)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, kCache, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, vCache, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, position, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, heads, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO(0, kvHeads, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, window, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, cacheLayout, IS_STRING, 0, "\'heads\'")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, slots, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, softcap, IS_DOUBLE, 0, "0.0")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, sinks, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, starts, Buffers\\TensorAggregate, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_GatedDeltaRule___construct, 0, 0, 6)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, g, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, beta, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, state, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, l2, _IS_BOOL, 0, "true")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, starts, Buffers\\TensorAggregate, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_CausalConv1d___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, state, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, silu, _IS_BOOL, 0, "false")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, starts, Buffers\\TensorAggregate, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_MatMulNbits___construct, 0, 0, 6)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, scales, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO(0, zeros, Buffers\\TensorAggregate, 1)
	ZEND_ARG_TYPE_INFO(0, n, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO(0, k, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, blockSize, IS_LONG, 0, "32")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_AttentionGrad___construct, 0, 0, 4)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, masked, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, causal, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_RmsNormGrad___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-6")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, offset, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, castBeforeScale, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_SoftmaxGrad___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "-1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_SiluGrad___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_RopeGrad___construct, 0, 0, 4)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, positions, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, theta, IS_DOUBLE, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rotaryDim, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, interleaved, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scaling, IS_ARRAY, 0, "array()")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_CrossEntropy___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, input, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, target, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, reduction, Skein\\Reduction, 0, "Skein\\Reduction::Mean")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, ignoreIndex, IS_LONG, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_CrossEntropyGrad___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, input, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, target, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, reduction, Skein\\Reduction, 0, "Skein\\Reduction::Mean")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, ignoreIndex, IS_LONG, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Adamw___construct, 0, 0, 5)
	ZEND_ARG_OBJ_TYPE_MASK(0, p, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, g, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, m, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, t, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, lr, Buffers\\TensorAggregate, MAY_BE_DOUBLE, "0.001")
	ZEND_ARG_OBJ_TYPE_MASK(0, beta1, Buffers\\TensorAggregate, MAY_BE_DOUBLE, "0.9")
	ZEND_ARG_OBJ_TYPE_MASK(0, beta2, Buffers\\TensorAggregate, MAY_BE_DOUBLE, "0.999")
	ZEND_ARG_OBJ_TYPE_MASK(0, eps, Buffers\\TensorAggregate, MAY_BE_DOUBLE, "1.0E-8")
	ZEND_ARG_OBJ_TYPE_MASK(0, weightDecay, Buffers\\TensorAggregate, MAY_BE_DOUBLE, "0.01")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Shard___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, axes, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Philox___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, seed, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, offset, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_SetRows___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, pool, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, rows, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Scan___construct, 0, 0, 3)
	ZEND_ARG_TYPE_INFO(0, body, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, init, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, length, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, reverse, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, checkpoint, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_WhileLoop___construct, 0, 0, 3)
	ZEND_ARG_TYPE_INFO(0, cond, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, body, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, init, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxIterations, IS_LONG, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Cond___construct, 0, 0, 3)
	ZEND_ARG_OBJ_INFO(0, pred, Buffers\\TensorAggregate, 0)
	ZEND_ARG_TYPE_INFO(0, true, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, false, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, operands, IS_ARRAY, 0, "array()")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_CustomVjp___construct, 0, 0, 3)
	ZEND_ARG_TYPE_INFO(0, f, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, bwd, IS_CALLABLE, 0)
	ZEND_ARG_TYPE_INFO(0, args, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Clamp___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_MASK(0, min, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_MASK(0, max, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Topk___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, k, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "-1")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, largest, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Conv2d___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, bias, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_MASK(0, stride, MAY_BE_ARRAY|MAY_BE_LONG, "1")
	ZEND_ARG_TYPE_MASK(0, padding, MAY_BE_ARRAY|MAY_BE_LONG, "0")
	ZEND_ARG_TYPE_MASK(0, dilation, MAY_BE_ARRAY|MAY_BE_LONG, "1")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, groups, IS_LONG, 0, "1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_GroupNorm___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, groups, IS_LONG, 0)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, weight, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, bias, Buffers\\TensorAggregate, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-5")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_SsmScan___construct, 0, 0, 6)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, dt, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, c, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, state, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, starts, Buffers\\TensorAggregate, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Conv2dGrad___construct, 0, 0, 3)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_MASK(0, stride, MAY_BE_ARRAY|MAY_BE_LONG, "1")
	ZEND_ARG_TYPE_MASK(0, padding, MAY_BE_ARRAY|MAY_BE_LONG, "0")
	ZEND_ARG_TYPE_MASK(0, dilation, MAY_BE_ARRAY|MAY_BE_LONG, "1")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, groups, IS_LONG, 0, "1")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_BatchNorm___construct arginfo_class_Skein_LayerNorm___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_BatchNormGrad___construct, 0, 0, 4)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, bias, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-5")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_LayerNormGrad___construct arginfo_class_Skein_BatchNormGrad___construct

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_GeluGrad___construct, 0, 0, 2)
	ZEND_ARG_OBJ_TYPE_MASK(0, dy, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\TensorAggregate, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, approximate, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_METHOD(Skein_Reshape, __construct);
ZEND_METHOD(Skein_Permute, __construct);
ZEND_METHOD(Skein_BroadcastTo, __construct);
ZEND_METHOD(Skein_Slice, __construct);
ZEND_METHOD(Skein_Pad, __construct);
ZEND_METHOD(Skein_Flip, __construct);
ZEND_METHOD(Skein_UpdateSlice, __construct);
ZEND_METHOD(Skein_Neg, __construct);
ZEND_METHOD(Skein_Exp, __construct);
ZEND_METHOD(Skein_Log, __construct);
ZEND_METHOD(Skein_Sqrt, __construct);
ZEND_METHOD(Skein_Sin, __construct);
ZEND_METHOD(Skein_Reciprocal, __construct);
ZEND_METHOD(Skein_Add, __construct);
ZEND_METHOD(Skein_Sub, __construct);
ZEND_METHOD(Skein_Mul, __construct);
ZEND_METHOD(Skein_Div, __construct);
ZEND_METHOD(Skein_Pow, __construct);
ZEND_METHOD(Skein_Maximum, __construct);
ZEND_METHOD(Skein_Less, __construct);
ZEND_METHOD(Skein_Equal, __construct);
ZEND_METHOD(Skein_FloorDivide, __construct);
ZEND_METHOD(Skein_Remainder, __construct);
ZEND_METHOD(Skein_Fmod, __construct);
ZEND_METHOD(Skein_BitwiseAnd, __construct);
ZEND_METHOD(Skein_BitwiseOr, __construct);
ZEND_METHOD(Skein_BitwiseXor, __construct);
ZEND_METHOD(Skein_BitwiseLeftShift, __construct);
ZEND_METHOD(Skein_BitwiseRightShift, __construct);
ZEND_METHOD(Skein_Where, __construct);
ZEND_METHOD(Skein_Cast, __construct);
ZEND_METHOD(Skein_Sum, __construct);
ZEND_METHOD(Skein_Max, __construct);
ZEND_METHOD(Skein_Prod, __construct);
ZEND_METHOD(Skein_MatMul, __construct);
ZEND_METHOD(Skein_Take, __construct);
ZEND_METHOD(Skein_Full, __construct);
ZEND_METHOD(Skein_Arange, __construct);
ZEND_METHOD(Skein_Contiguous, __construct);
ZEND_METHOD(Skein_ScatterAdd, __construct);
ZEND_METHOD(Skein_ShapeOf, __construct);
ZEND_METHOD(Skein_Concat, __construct);
ZEND_METHOD(Skein_Cos, __construct);
ZEND_METHOD(Skein_Tanh, __construct);
ZEND_METHOD(Skein_Erf, __construct);
ZEND_METHOD(Skein_Sigmoid, __construct);
ZEND_METHOD(Skein_Constant, __construct);
ZEND_METHOD(Skein_Dim, __construct);
ZEND_METHOD(Skein_ScatterMax, __construct);
ZEND_METHOD(Skein_ScatterMin, __construct);
ZEND_METHOD(Skein_Bitcast, __construct);
ZEND_METHOD(Skein_Real, __construct);
ZEND_METHOD(Skein_Imag, __construct);
ZEND_METHOD(Skein_Complex, __construct);
ZEND_METHOD(Skein_RmsNorm, __construct);
ZEND_METHOD(Skein_LayerNorm, __construct);
ZEND_METHOD(Skein_Softmax, __construct);
ZEND_METHOD(Skein_Silu, __construct);
ZEND_METHOD(Skein_Gelu, __construct);
ZEND_METHOD(Skein_Softplus, __construct);
ZEND_METHOD(Skein_Rope, __construct);
ZEND_METHOD(Skein_RopeTables, __construct);
ZEND_METHOD(Skein_Attention, __construct);
ZEND_METHOD(Skein_AttentionKv, __construct);
ZEND_METHOD(Skein_GatedDeltaRule, __construct);
ZEND_METHOD(Skein_CausalConv1d, __construct);
ZEND_METHOD(Skein_MatMulNbits, __construct);
ZEND_METHOD(Skein_AttentionGrad, __construct);
ZEND_METHOD(Skein_RmsNormGrad, __construct);
ZEND_METHOD(Skein_SoftmaxGrad, __construct);
ZEND_METHOD(Skein_SiluGrad, __construct);
ZEND_METHOD(Skein_RopeGrad, __construct);
ZEND_METHOD(Skein_CrossEntropy, __construct);
ZEND_METHOD(Skein_CrossEntropyGrad, __construct);
ZEND_METHOD(Skein_Adamw, __construct);
ZEND_METHOD(Skein_Shard, __construct);
ZEND_METHOD(Skein_Philox, __construct);
ZEND_METHOD(Skein_SetRows, __construct);
ZEND_METHOD(Skein_Scan, __construct);
ZEND_METHOD(Skein_WhileLoop, __construct);
ZEND_METHOD(Skein_Cond, __construct);
ZEND_METHOD(Skein_CustomVjp, __construct);
ZEND_METHOD(Skein_Clamp, __construct);
ZEND_METHOD(Skein_Topk, __construct);
ZEND_METHOD(Skein_Conv2d, __construct);
ZEND_METHOD(Skein_GroupNorm, __construct);
ZEND_METHOD(Skein_SsmScan, __construct);
ZEND_METHOD(Skein_Conv2dGrad, __construct);
ZEND_METHOD(Skein_BatchNorm, __construct);
ZEND_METHOD(Skein_BatchNormGrad, __construct);
ZEND_METHOD(Skein_LayerNormGrad, __construct);
ZEND_METHOD(Skein_GeluGrad, __construct);

static const zend_function_entry class_Skein_Reshape_methods[] = {
	ZEND_ME(Skein_Reshape, __construct, arginfo_class_Skein_Reshape___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Permute_methods[] = {
	ZEND_ME(Skein_Permute, __construct, arginfo_class_Skein_Permute___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BroadcastTo_methods[] = {
	ZEND_ME(Skein_BroadcastTo, __construct, arginfo_class_Skein_BroadcastTo___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Slice_methods[] = {
	ZEND_ME(Skein_Slice, __construct, arginfo_class_Skein_Slice___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Pad_methods[] = {
	ZEND_ME(Skein_Pad, __construct, arginfo_class_Skein_Pad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Flip_methods[] = {
	ZEND_ME(Skein_Flip, __construct, arginfo_class_Skein_Flip___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_UpdateSlice_methods[] = {
	ZEND_ME(Skein_UpdateSlice, __construct, arginfo_class_Skein_UpdateSlice___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Neg_methods[] = {
	ZEND_ME(Skein_Neg, __construct, arginfo_class_Skein_Neg___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Exp_methods[] = {
	ZEND_ME(Skein_Exp, __construct, arginfo_class_Skein_Exp___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Log_methods[] = {
	ZEND_ME(Skein_Log, __construct, arginfo_class_Skein_Log___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Sqrt_methods[] = {
	ZEND_ME(Skein_Sqrt, __construct, arginfo_class_Skein_Sqrt___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Sin_methods[] = {
	ZEND_ME(Skein_Sin, __construct, arginfo_class_Skein_Sin___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Reciprocal_methods[] = {
	ZEND_ME(Skein_Reciprocal, __construct, arginfo_class_Skein_Reciprocal___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Add_methods[] = {
	ZEND_ME(Skein_Add, __construct, arginfo_class_Skein_Add___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Sub_methods[] = {
	ZEND_ME(Skein_Sub, __construct, arginfo_class_Skein_Sub___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Mul_methods[] = {
	ZEND_ME(Skein_Mul, __construct, arginfo_class_Skein_Mul___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Div_methods[] = {
	ZEND_ME(Skein_Div, __construct, arginfo_class_Skein_Div___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Pow_methods[] = {
	ZEND_ME(Skein_Pow, __construct, arginfo_class_Skein_Pow___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Maximum_methods[] = {
	ZEND_ME(Skein_Maximum, __construct, arginfo_class_Skein_Maximum___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Less_methods[] = {
	ZEND_ME(Skein_Less, __construct, arginfo_class_Skein_Less___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Equal_methods[] = {
	ZEND_ME(Skein_Equal, __construct, arginfo_class_Skein_Equal___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_FloorDivide_methods[] = {
	ZEND_ME(Skein_FloorDivide, __construct, arginfo_class_Skein_FloorDivide___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Remainder_methods[] = {
	ZEND_ME(Skein_Remainder, __construct, arginfo_class_Skein_Remainder___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Fmod_methods[] = {
	ZEND_ME(Skein_Fmod, __construct, arginfo_class_Skein_Fmod___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BitwiseAnd_methods[] = {
	ZEND_ME(Skein_BitwiseAnd, __construct, arginfo_class_Skein_BitwiseAnd___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BitwiseOr_methods[] = {
	ZEND_ME(Skein_BitwiseOr, __construct, arginfo_class_Skein_BitwiseOr___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BitwiseXor_methods[] = {
	ZEND_ME(Skein_BitwiseXor, __construct, arginfo_class_Skein_BitwiseXor___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BitwiseLeftShift_methods[] = {
	ZEND_ME(Skein_BitwiseLeftShift, __construct, arginfo_class_Skein_BitwiseLeftShift___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BitwiseRightShift_methods[] = {
	ZEND_ME(Skein_BitwiseRightShift, __construct, arginfo_class_Skein_BitwiseRightShift___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Where_methods[] = {
	ZEND_ME(Skein_Where, __construct, arginfo_class_Skein_Where___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Cast_methods[] = {
	ZEND_ME(Skein_Cast, __construct, arginfo_class_Skein_Cast___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Sum_methods[] = {
	ZEND_ME(Skein_Sum, __construct, arginfo_class_Skein_Sum___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Max_methods[] = {
	ZEND_ME(Skein_Max, __construct, arginfo_class_Skein_Max___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Prod_methods[] = {
	ZEND_ME(Skein_Prod, __construct, arginfo_class_Skein_Prod___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_MatMul_methods[] = {
	ZEND_ME(Skein_MatMul, __construct, arginfo_class_Skein_MatMul___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Take_methods[] = {
	ZEND_ME(Skein_Take, __construct, arginfo_class_Skein_Take___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Full_methods[] = {
	ZEND_ME(Skein_Full, __construct, arginfo_class_Skein_Full___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Arange_methods[] = {
	ZEND_ME(Skein_Arange, __construct, arginfo_class_Skein_Arange___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Contiguous_methods[] = {
	ZEND_ME(Skein_Contiguous, __construct, arginfo_class_Skein_Contiguous___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_ScatterAdd_methods[] = {
	ZEND_ME(Skein_ScatterAdd, __construct, arginfo_class_Skein_ScatterAdd___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_ShapeOf_methods[] = {
	ZEND_ME(Skein_ShapeOf, __construct, arginfo_class_Skein_ShapeOf___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Concat_methods[] = {
	ZEND_ME(Skein_Concat, __construct, arginfo_class_Skein_Concat___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Cos_methods[] = {
	ZEND_ME(Skein_Cos, __construct, arginfo_class_Skein_Cos___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Tanh_methods[] = {
	ZEND_ME(Skein_Tanh, __construct, arginfo_class_Skein_Tanh___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Erf_methods[] = {
	ZEND_ME(Skein_Erf, __construct, arginfo_class_Skein_Erf___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Sigmoid_methods[] = {
	ZEND_ME(Skein_Sigmoid, __construct, arginfo_class_Skein_Sigmoid___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Constant_methods[] = {
	ZEND_ME(Skein_Constant, __construct, arginfo_class_Skein_Constant___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Dim_methods[] = {
	ZEND_ME(Skein_Dim, __construct, arginfo_class_Skein_Dim___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_ScatterMax_methods[] = {
	ZEND_ME(Skein_ScatterMax, __construct, arginfo_class_Skein_ScatterMax___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_ScatterMin_methods[] = {
	ZEND_ME(Skein_ScatterMin, __construct, arginfo_class_Skein_ScatterMin___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Bitcast_methods[] = {
	ZEND_ME(Skein_Bitcast, __construct, arginfo_class_Skein_Bitcast___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Real_methods[] = {
	ZEND_ME(Skein_Real, __construct, arginfo_class_Skein_Real___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Imag_methods[] = {
	ZEND_ME(Skein_Imag, __construct, arginfo_class_Skein_Imag___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Complex_methods[] = {
	ZEND_ME(Skein_Complex, __construct, arginfo_class_Skein_Complex___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_RmsNorm_methods[] = {
	ZEND_ME(Skein_RmsNorm, __construct, arginfo_class_Skein_RmsNorm___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_LayerNorm_methods[] = {
	ZEND_ME(Skein_LayerNorm, __construct, arginfo_class_Skein_LayerNorm___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Softmax_methods[] = {
	ZEND_ME(Skein_Softmax, __construct, arginfo_class_Skein_Softmax___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Silu_methods[] = {
	ZEND_ME(Skein_Silu, __construct, arginfo_class_Skein_Silu___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Gelu_methods[] = {
	ZEND_ME(Skein_Gelu, __construct, arginfo_class_Skein_Gelu___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Softplus_methods[] = {
	ZEND_ME(Skein_Softplus, __construct, arginfo_class_Skein_Softplus___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Rope_methods[] = {
	ZEND_ME(Skein_Rope, __construct, arginfo_class_Skein_Rope___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_RopeTables_methods[] = {
	ZEND_ME(Skein_RopeTables, __construct, arginfo_class_Skein_RopeTables___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Attention_methods[] = {
	ZEND_ME(Skein_Attention, __construct, arginfo_class_Skein_Attention___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_AttentionKv_methods[] = {
	ZEND_ME(Skein_AttentionKv, __construct, arginfo_class_Skein_AttentionKv___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_GatedDeltaRule_methods[] = {
	ZEND_ME(Skein_GatedDeltaRule, __construct, arginfo_class_Skein_GatedDeltaRule___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_CausalConv1d_methods[] = {
	ZEND_ME(Skein_CausalConv1d, __construct, arginfo_class_Skein_CausalConv1d___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_MatMulNbits_methods[] = {
	ZEND_ME(Skein_MatMulNbits, __construct, arginfo_class_Skein_MatMulNbits___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_AttentionGrad_methods[] = {
	ZEND_ME(Skein_AttentionGrad, __construct, arginfo_class_Skein_AttentionGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_RmsNormGrad_methods[] = {
	ZEND_ME(Skein_RmsNormGrad, __construct, arginfo_class_Skein_RmsNormGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_SoftmaxGrad_methods[] = {
	ZEND_ME(Skein_SoftmaxGrad, __construct, arginfo_class_Skein_SoftmaxGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_SiluGrad_methods[] = {
	ZEND_ME(Skein_SiluGrad, __construct, arginfo_class_Skein_SiluGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_RopeGrad_methods[] = {
	ZEND_ME(Skein_RopeGrad, __construct, arginfo_class_Skein_RopeGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_CrossEntropy_methods[] = {
	ZEND_ME(Skein_CrossEntropy, __construct, arginfo_class_Skein_CrossEntropy___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_CrossEntropyGrad_methods[] = {
	ZEND_ME(Skein_CrossEntropyGrad, __construct, arginfo_class_Skein_CrossEntropyGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Adamw_methods[] = {
	ZEND_ME(Skein_Adamw, __construct, arginfo_class_Skein_Adamw___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Shard_methods[] = {
	ZEND_ME(Skein_Shard, __construct, arginfo_class_Skein_Shard___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Philox_methods[] = {
	ZEND_ME(Skein_Philox, __construct, arginfo_class_Skein_Philox___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_SetRows_methods[] = {
	ZEND_ME(Skein_SetRows, __construct, arginfo_class_Skein_SetRows___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Scan_methods[] = {
	ZEND_ME(Skein_Scan, __construct, arginfo_class_Skein_Scan___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_WhileLoop_methods[] = {
	ZEND_ME(Skein_WhileLoop, __construct, arginfo_class_Skein_WhileLoop___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Cond_methods[] = {
	ZEND_ME(Skein_Cond, __construct, arginfo_class_Skein_Cond___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_CustomVjp_methods[] = {
	ZEND_ME(Skein_CustomVjp, __construct, arginfo_class_Skein_CustomVjp___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Clamp_methods[] = {
	ZEND_ME(Skein_Clamp, __construct, arginfo_class_Skein_Clamp___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Topk_methods[] = {
	ZEND_ME(Skein_Topk, __construct, arginfo_class_Skein_Topk___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Conv2d_methods[] = {
	ZEND_ME(Skein_Conv2d, __construct, arginfo_class_Skein_Conv2d___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_GroupNorm_methods[] = {
	ZEND_ME(Skein_GroupNorm, __construct, arginfo_class_Skein_GroupNorm___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_SsmScan_methods[] = {
	ZEND_ME(Skein_SsmScan, __construct, arginfo_class_Skein_SsmScan___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Conv2dGrad_methods[] = {
	ZEND_ME(Skein_Conv2dGrad, __construct, arginfo_class_Skein_Conv2dGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BatchNorm_methods[] = {
	ZEND_ME(Skein_BatchNorm, __construct, arginfo_class_Skein_BatchNorm___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_BatchNormGrad_methods[] = {
	ZEND_ME(Skein_BatchNormGrad, __construct, arginfo_class_Skein_BatchNormGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_LayerNormGrad_methods[] = {
	ZEND_ME(Skein_LayerNormGrad, __construct, arginfo_class_Skein_LayerNormGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_GeluGrad_methods[] = {
	ZEND_ME(Skein_GeluGrad, __construct, arginfo_class_Skein_GeluGrad___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};
