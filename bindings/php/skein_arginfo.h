/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: e5a0e9baf0857cbfd68054d2c17223e1ecdea5a3 */

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_set_waiter, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, waiter, IS_CALLABLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_waiter, 0, 0, IS_CALLABLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_backends, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

#define arginfo_Skein_devices arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_devices_fingerprint, 0, 0, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_reshape, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_permute_dims, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, axes, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

#define arginfo_Skein_broadcast_to arginfo_Skein_reshape

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_slice, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, ranges, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_pad, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, widths, IS_ARRAY, 0)
	ZEND_ARG_TYPE_MASK(0, value, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, "0")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_flip, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_MASK(0, axis, MAY_BE_LONG|MAY_BE_ARRAY|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_update_slice, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, values, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, start, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_neg, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
ZEND_END_ARG_INFO()

#define arginfo_Skein_exp arginfo_Skein_neg

#define arginfo_Skein_log arginfo_Skein_neg

#define arginfo_Skein_sqrt arginfo_Skein_neg

#define arginfo_Skein_sin arginfo_Skein_neg

#define arginfo_Skein_reciprocal arginfo_Skein_neg

#define arginfo_Skein_cos arginfo_Skein_neg

#define arginfo_Skein_tanh arginfo_Skein_neg

#define arginfo_Skein_erf arginfo_Skein_neg

#define arginfo_Skein_sigmoid arginfo_Skein_neg

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_concat, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_TYPE_INFO(0, tensors, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_add, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
ZEND_END_ARG_INFO()

#define arginfo_Skein_sub arginfo_Skein_add

#define arginfo_Skein_mul arginfo_Skein_add

#define arginfo_Skein_div arginfo_Skein_add

#define arginfo_Skein_pow arginfo_Skein_add

#define arginfo_Skein_maximum arginfo_Skein_add

#define arginfo_Skein_less arginfo_Skein_add

#define arginfo_Skein_equal arginfo_Skein_add

#define arginfo_Skein_floor_divide arginfo_Skein_add

#define arginfo_Skein_remainder arginfo_Skein_add

#define arginfo_Skein_bitwise_and arginfo_Skein_add

#define arginfo_Skein_bitwise_or arginfo_Skein_add

#define arginfo_Skein_bitwise_xor arginfo_Skein_add

#define arginfo_Skein_bitwise_left_shift arginfo_Skein_add

#define arginfo_Skein_bitwise_right_shift arginfo_Skein_add

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_where, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, cond, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_cast, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_INFO(0, dtype, Buffers\\DType, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_sum, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_MASK(0, axis, MAY_BE_LONG|MAY_BE_ARRAY|MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, keepdims, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

#define arginfo_Skein_max arginfo_Skein_sum

#define arginfo_Skein_prod arginfo_Skein_sum

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_matmul, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, a, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, precision, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_set_matmul_precision, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, precision, IS_STRING, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_take, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_full, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
	ZEND_ARG_TYPE_MASK(0, value, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_arange, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, stop, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
	ZEND_ARG_OBJ_TYPE_MASK(0, step, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE, "1")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
ZEND_END_ARG_INFO()

#define arginfo_Skein_contiguous arginfo_Skein_neg

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_topk, 0, 2, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO(0, k, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "-1")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, largest, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_scatter_add, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, updates, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

#define arginfo_Skein_shape_of arginfo_Skein_neg

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_rms_norm, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-6")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, offset, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, castBeforeScale, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_layer_norm, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
	ZEND_ARG_OBJ_TYPE_MASK(0, bias, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, eps, IS_DOUBLE, 0, "1.0E-5")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_softmax, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, axis, IS_LONG, 0, "-1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_cross_entropy, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, input, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, target, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, reduction, IS_STRING, 0, "\'mean\'")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, ignoreIndex, IS_LONG, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_silu, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_gelu, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, approximate, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

#define arginfo_Skein_softplus arginfo_Skein_silu

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_clamp, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG|MAY_BE_DOUBLE, NULL)
	ZEND_ARG_TYPE_MASK(0, min, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_MASK(0, max, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_rope, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, positions, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, theta, IS_DOUBLE, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rotaryDim, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, interleaved, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scaling, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_rope_tables, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, cos, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, sin, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rotaryDim, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, interleaved, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_attention, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, masked, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, causal, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_attention_kv, 0, 8, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, kCache, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, vCache, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, position, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, heads, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO(0, kvHeads, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, window, IS_LONG, 0, "0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, cacheLayout, IS_STRING, 0, "\'heads\'")
	ZEND_ARG_OBJ_TYPE_MASK(0, slots, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_set_rows, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, pool, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, indices, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, rows, Buffers\\Tensor|Skein\\Expression, 0, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_gated_delta_rule, 0, 6, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, q, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, k, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, g, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, beta, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, state, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, scale, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, l2, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_shard, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, axes, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_scan_loop, 0, 6, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, outputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, carryParams, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, rowParams, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, init, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, xs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, length, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, reverse, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, checkpoint, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_while_loop_op, 0, 4, IS_ARRAY, 0)
	ZEND_ARG_OBJ_INFO(0, cond, Skein\\Expression, 0)
	ZEND_ARG_TYPE_INFO(0, next, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, carryParams, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, init, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxTrips, IS_LONG, 0, "-1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_cond_op, 0, 3, IS_ARRAY, 0)
	ZEND_ARG_OBJ_INFO(0, pred, Skein\\Expression, 0)
	ZEND_ARG_TYPE_INFO(0, trueOutputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, falseOutputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, params, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, operands, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_custom_vjp_op, 0, 5, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, outputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, params, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, cotangents, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, grads, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, operands, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_philox, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, seed, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, offset, Buffers\\Tensor|Skein\\Expression, MAY_BE_LONG, NULL)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_tap, 0, 2, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, label, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_MASK_EX(arginfo_Skein_eager, 0, 0, MAY_BE_STRING|MAY_BE_FALSE)
	ZEND_ARG_TYPE_MASK(0, backend, MAY_BE_STRING|MAY_BE_BOOL|MAY_BE_NULL, "\'reference\'")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_adamw, 0, 5, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, p, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, g, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, m, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, v, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, t, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, lr, Buffers\\Tensor|Skein\\Expression, MAY_BE_DOUBLE, "0.001")
	ZEND_ARG_OBJ_TYPE_MASK(0, beta1, Buffers\\Tensor|Skein\\Expression, MAY_BE_DOUBLE, "0.9")
	ZEND_ARG_OBJ_TYPE_MASK(0, beta2, Buffers\\Tensor|Skein\\Expression, MAY_BE_DOUBLE, "0.999")
	ZEND_ARG_OBJ_TYPE_MASK(0, eps, Buffers\\Tensor|Skein\\Expression, MAY_BE_DOUBLE, "1.0E-8")
	ZEND_ARG_OBJ_TYPE_MASK(0, weightDecay, Buffers\\Tensor|Skein\\Expression, MAY_BE_DOUBLE, "0.01")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_causal_conv1d, 0, 3, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, state, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, weight, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, silu, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_quantized, 0, 3, Skein\\Expression, 0)
	ZEND_ARG_OBJ_INFO(0, bytes, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_quantize_blocks, 0, 2, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, x, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_dequantize_blocks, 0, 3, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, blocks, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_quantize, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, format, IS_STRING, 0, "\'q8_1\'")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_op_schema, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, name, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_grad, 0, 2, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, y, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, wrt, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, seed, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_load, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_save, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, values, Skein\\Graph, MAY_BE_ARRAY, NULL)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_tensors_info, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_copy_into, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, dst, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, src, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_matmul_nbits, 0, 6, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, x, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, b, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, scales, Buffers\\Tensor|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, zeros, Buffers\\Tensor|Skein\\Expression, MAY_BE_NULL, NULL)
	ZEND_ARG_TYPE_INFO(0, n, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO(0, k, IS_LONG, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, blockSize, IS_LONG, 0, "32")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Expression___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Closure|Skein\\Expression|Buffers\\TensorInterface|Buffers\\Tensor, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_VARIADIC_OBJ_TYPE_MASK(0, then, Closure|Skein\\Expression, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_of, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Closure|Skein\\Expression|Buffers\\TensorInterface|Buffers\\Tensor, MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_VARIADIC_OBJ_TYPE_MASK(0, then, Closure|Skein\\Expression, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_getTensor, 0, 0, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_compute, 0, 0, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_computeInto, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, out, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Expression_stats arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_value, 0, 0, Buffers\\Tensor, 1)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Expression___toString arginfo_Skein_devices_fingerprint

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_withInputs, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, bindings, SplObjectStorage, MAY_BE_ARRAY, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_offsetExists, 0, 1, _IS_BOOL, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_offsetGet, 0, 1, IS_MIXED, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_offsetSet, 0, 2, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
	ZEND_ARG_TYPE_INFO(0, value, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_offsetUnset, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, offset, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Operation___construct, 0, 0, 1)
	ZEND_ARG_TYPE_INFO(0, op, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, operands, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, settings, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Input___construct, 0, 0, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, shape, IS_ARRAY, 1, "null")
	ZEND_ARG_OBJ_TYPE_MASK(0, default, Buffers\\Tensor, MAY_BE_BOOL|MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Parameter___construct, 0, 0, 1)
	ZEND_ARG_OBJ_INFO(0, value, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, trainable, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Parameter_assign, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, value, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Callback___construct, 0, 0, 1)
	ZEND_ARG_OBJ_INFO(0, compute, Closure, 0)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, gradient, Closure, 1, "null")
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, dtype, Buffers\\DType, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, shape, IS_ARRAY, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Graph___construct, 0, 0, 1)
	ZEND_ARG_TYPE_INFO(0, outputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_compute, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, inputs, IS_ARRAY, 0)
	ZEND_ARG_VARIADIC_TYPE_INFO(0, names, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_computeInto, 0, 2, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, outputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, inputs, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withInputs, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, bindings, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withBackend, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, name, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_placement, 0, 0, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Graph_stats arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_config, 0, 0, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, settings, Skein\\Context, MAY_BE_ARRAY|MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withContext, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_OBJ_INFO(0, context, Skein\\Context, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withMetadata, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, metadata, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_eager, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, inputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, each, IS_CALLABLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, backend, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Graph_labels arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withTaps, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, labels, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_findNonFinite, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, inputs, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, backend, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withDimensions, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, bounds, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Graph_withProject, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_OBJ_INFO(0, project, Skein\\Project, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rank, IS_STRING, 0, "\'normal\'")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Graph_memory arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Graph_reside, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, where, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Project___construct, 0, 0, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, devices, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, leaseTimeout, IS_DOUBLE, 0, "30.0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, spill, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, movable, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, cache, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, holdWindow, IS_DOUBLE, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_holdWindow, 0, 0, IS_DOUBLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_setHoldWindow, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, seconds, IS_DOUBLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_open, 0, 1, Skein\\Project, 0)
	ZEND_ARG_TYPE_INFO(0, dir, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_save, 0, 0, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, dir, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, copyModels, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_folder, 0, 0, IS_STRING, 1)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project_models arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_movable, 0, 0, _IS_BOOL, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project_cacheDir arginfo_class_Skein_Project_folder

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_default, 0, 0, Skein\\Project, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_setBudget, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, device, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, budget, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, fraction, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, reserve, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, role, IS_STRING, 0, "\'compute\'")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_setRunsPerRound, 0, 2, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, name, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, runs, IS_DOUBLE, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_attach, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rank, IS_STRING, 0, "\'normal\'")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_load, 0, 1, Skein\\models\\CausalLM, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rank, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, devices, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project_memory arginfo_Skein_backends

#define arginfo_class_Skein_Project_explain arginfo_Skein_devices_fingerprint

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Context___construct, 0, 0, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, priority, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, matmulPrecision, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, deterministic, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, fusedKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, requireKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, backend, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, devices, IS_ARRAY, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, placement, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, waiter, IS_CALLABLE, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withPriority, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, priority, IS_STRING, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withMatmulPrecision, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, precision, IS_STRING, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withDeterministic, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, value, _IS_BOOL, 1)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Context_withFusedKernels arginfo_class_Skein_Context_withDeterministic

#define arginfo_class_Skein_Context_withRequireKernels arginfo_class_Skein_Context_withDeterministic

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withBackend, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, name, IS_STRING, 1)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withDevices, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, devices, IS_ARRAY, 1)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, placement, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withWaiter, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, waiter, IS_CALLABLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_withBatching, 0, 0, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, batching, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatch, IS_LONG, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatchTokens, IS_LONG, 1, "null")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Context_toArray arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_default, 0, 0, Skein\\Context, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Context_setDefault, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, context, Skein\\Context, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Context_fromResolved, 0, 1, Skein\\Context, 0)
	ZEND_ARG_TYPE_INFO(0, resolved, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_set_waiter);
ZEND_FUNCTION(Skein_waiter);
ZEND_FUNCTION(Skein_backends);
ZEND_FUNCTION(Skein_devices);
ZEND_FUNCTION(Skein_devices_fingerprint);
ZEND_FUNCTION(Skein_reshape);
ZEND_FUNCTION(Skein_permute_dims);
ZEND_FUNCTION(Skein_broadcast_to);
ZEND_FUNCTION(Skein_slice);
ZEND_FUNCTION(Skein_pad);
ZEND_FUNCTION(Skein_flip);
ZEND_FUNCTION(Skein_update_slice);
ZEND_FUNCTION(Skein_neg);
ZEND_FUNCTION(Skein_exp);
ZEND_FUNCTION(Skein_log);
ZEND_FUNCTION(Skein_sqrt);
ZEND_FUNCTION(Skein_sin);
ZEND_FUNCTION(Skein_reciprocal);
ZEND_FUNCTION(Skein_cos);
ZEND_FUNCTION(Skein_tanh);
ZEND_FUNCTION(Skein_erf);
ZEND_FUNCTION(Skein_sigmoid);
ZEND_FUNCTION(Skein_concat);
ZEND_FUNCTION(Skein_add);
ZEND_FUNCTION(Skein_sub);
ZEND_FUNCTION(Skein_mul);
ZEND_FUNCTION(Skein_div);
ZEND_FUNCTION(Skein_pow);
ZEND_FUNCTION(Skein_maximum);
ZEND_FUNCTION(Skein_less);
ZEND_FUNCTION(Skein_equal);
ZEND_FUNCTION(Skein_floor_divide);
ZEND_FUNCTION(Skein_remainder);
ZEND_FUNCTION(Skein_bitwise_and);
ZEND_FUNCTION(Skein_bitwise_or);
ZEND_FUNCTION(Skein_bitwise_xor);
ZEND_FUNCTION(Skein_bitwise_left_shift);
ZEND_FUNCTION(Skein_bitwise_right_shift);
ZEND_FUNCTION(Skein_where);
ZEND_FUNCTION(Skein_cast);
ZEND_FUNCTION(Skein_sum);
ZEND_FUNCTION(Skein_max);
ZEND_FUNCTION(Skein_prod);
ZEND_FUNCTION(Skein_matmul);
ZEND_FUNCTION(Skein_set_matmul_precision);
ZEND_FUNCTION(Skein_take);
ZEND_FUNCTION(Skein_full);
ZEND_FUNCTION(Skein_arange);
ZEND_FUNCTION(Skein_contiguous);
ZEND_FUNCTION(Skein_topk);
ZEND_FUNCTION(Skein_scatter_add);
ZEND_FUNCTION(Skein_shape_of);
ZEND_FUNCTION(Skein_rms_norm);
ZEND_FUNCTION(Skein_layer_norm);
ZEND_FUNCTION(Skein_softmax);
ZEND_FUNCTION(Skein_cross_entropy);
ZEND_FUNCTION(Skein_silu);
ZEND_FUNCTION(Skein_gelu);
ZEND_FUNCTION(Skein_softplus);
ZEND_FUNCTION(Skein_clamp);
ZEND_FUNCTION(Skein_rope);
ZEND_FUNCTION(Skein_rope_tables);
ZEND_FUNCTION(Skein_attention);
ZEND_FUNCTION(Skein_attention_kv);
ZEND_FUNCTION(Skein_set_rows);
ZEND_FUNCTION(Skein_gated_delta_rule);
ZEND_FUNCTION(Skein_shard);
ZEND_FUNCTION(Skein_scan_loop);
ZEND_FUNCTION(Skein_while_loop_op);
ZEND_FUNCTION(Skein_cond_op);
ZEND_FUNCTION(Skein_custom_vjp_op);
ZEND_FUNCTION(Skein_philox);
ZEND_FUNCTION(Skein_tap);
ZEND_FUNCTION(Skein_eager);
ZEND_FUNCTION(Skein_adamw);
ZEND_FUNCTION(Skein_causal_conv1d);
ZEND_FUNCTION(Skein_quantized);
ZEND_FUNCTION(Skein_quantize_blocks);
ZEND_FUNCTION(Skein_dequantize_blocks);
ZEND_FUNCTION(Skein_quantize);
ZEND_FUNCTION(Skein_op_schema);
ZEND_FUNCTION(Skein_grad);
ZEND_FUNCTION(Skein_load);
ZEND_FUNCTION(Skein_save);
ZEND_FUNCTION(Skein_tensors_info);
ZEND_FUNCTION(Skein_copy_into);
ZEND_FUNCTION(Skein_matmul_nbits);
ZEND_METHOD(Skein_Expression, __construct);
ZEND_METHOD(Skein_Expression, of);
ZEND_METHOD(Skein_Expression, getTensor);
ZEND_METHOD(Skein_Expression, compute);
ZEND_METHOD(Skein_Expression, computeInto);
ZEND_METHOD(Skein_Expression, stats);
ZEND_METHOD(Skein_Expression, value);
ZEND_METHOD(Skein_Expression, __toString);
ZEND_METHOD(Skein_Expression, withInputs);
ZEND_METHOD(Skein_Expression, offsetExists);
ZEND_METHOD(Skein_Expression, offsetGet);
ZEND_METHOD(Skein_Expression, offsetSet);
ZEND_METHOD(Skein_Expression, offsetUnset);
ZEND_METHOD(Skein_Operation, __construct);
ZEND_METHOD(Skein_Input, __construct);
ZEND_METHOD(Skein_Parameter, __construct);
ZEND_METHOD(Skein_Parameter, assign);
ZEND_METHOD(Skein_Callback, __construct);
ZEND_METHOD(Skein_Graph, __construct);
ZEND_METHOD(Skein_Graph, compute);
ZEND_METHOD(Skein_Graph, computeInto);
ZEND_METHOD(Skein_Graph, withInputs);
ZEND_METHOD(Skein_Graph, withBackend);
ZEND_METHOD(Skein_Graph, placement);
ZEND_METHOD(Skein_Graph, stats);
ZEND_METHOD(Skein_Graph, config);
ZEND_METHOD(Skein_Graph, withContext);
ZEND_METHOD(Skein_Graph, withMetadata);
ZEND_METHOD(Skein_Graph, eager);
ZEND_METHOD(Skein_Graph, labels);
ZEND_METHOD(Skein_Graph, withTaps);
ZEND_METHOD(Skein_Graph, findNonFinite);
ZEND_METHOD(Skein_Graph, withDimensions);
ZEND_METHOD(Skein_Graph, withProject);
ZEND_METHOD(Skein_Graph, memory);
ZEND_METHOD(Skein_Graph, reside);
ZEND_METHOD(Skein_Project, __construct);
ZEND_METHOD(Skein_Project, holdWindow);
ZEND_METHOD(Skein_Project, setHoldWindow);
ZEND_METHOD(Skein_Project, open);
ZEND_METHOD(Skein_Project, save);
ZEND_METHOD(Skein_Project, folder);
ZEND_METHOD(Skein_Project, models);
ZEND_METHOD(Skein_Project, movable);
ZEND_METHOD(Skein_Project, cacheDir);
ZEND_METHOD(Skein_Project, default);
ZEND_METHOD(Skein_Project, setBudget);
ZEND_METHOD(Skein_Project, setRunsPerRound);
ZEND_METHOD(Skein_Project, attach);
ZEND_METHOD(Skein_Project, load);
ZEND_METHOD(Skein_Project, memory);
ZEND_METHOD(Skein_Project, explain);
ZEND_METHOD(Skein_Context, __construct);
ZEND_METHOD(Skein_Context, withPriority);
ZEND_METHOD(Skein_Context, withMatmulPrecision);
ZEND_METHOD(Skein_Context, withDeterministic);
ZEND_METHOD(Skein_Context, withFusedKernels);
ZEND_METHOD(Skein_Context, withRequireKernels);
ZEND_METHOD(Skein_Context, withBackend);
ZEND_METHOD(Skein_Context, withDevices);
ZEND_METHOD(Skein_Context, withWaiter);
ZEND_METHOD(Skein_Context, withBatching);
ZEND_METHOD(Skein_Context, toArray);
ZEND_METHOD(Skein_Context, default);
ZEND_METHOD(Skein_Context, setDefault);
ZEND_METHOD(Skein_Context, fromResolved);

static const zend_function_entry ext_functions[] = {
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "set_waiter"), zif_Skein_set_waiter, arginfo_Skein_set_waiter, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "waiter"), zif_Skein_waiter, arginfo_Skein_waiter, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "backends"), zif_Skein_backends, arginfo_Skein_backends, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices"), zif_Skein_devices, arginfo_Skein_devices, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices_fingerprint"), zif_Skein_devices_fingerprint, arginfo_Skein_devices_fingerprint, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "reshape"), zif_Skein_reshape, arginfo_Skein_reshape, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "permute_dims"), zif_Skein_permute_dims, arginfo_Skein_permute_dims, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "broadcast_to"), zif_Skein_broadcast_to, arginfo_Skein_broadcast_to, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "slice"), zif_Skein_slice, arginfo_Skein_slice, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "pad"), zif_Skein_pad, arginfo_Skein_pad, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "flip"), zif_Skein_flip, arginfo_Skein_flip, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "update_slice"), zif_Skein_update_slice, arginfo_Skein_update_slice, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "neg"), zif_Skein_neg, arginfo_Skein_neg, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "exp"), zif_Skein_exp, arginfo_Skein_exp, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "log"), zif_Skein_log, arginfo_Skein_log, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "sqrt"), zif_Skein_sqrt, arginfo_Skein_sqrt, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "sin"), zif_Skein_sin, arginfo_Skein_sin, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "reciprocal"), zif_Skein_reciprocal, arginfo_Skein_reciprocal, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "cos"), zif_Skein_cos, arginfo_Skein_cos, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tanh"), zif_Skein_tanh, arginfo_Skein_tanh, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "erf"), zif_Skein_erf, arginfo_Skein_erf, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "sigmoid"), zif_Skein_sigmoid, arginfo_Skein_sigmoid, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "concat"), zif_Skein_concat, arginfo_Skein_concat, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "add"), zif_Skein_add, arginfo_Skein_add, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "sub"), zif_Skein_sub, arginfo_Skein_sub, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "mul"), zif_Skein_mul, arginfo_Skein_mul, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "div"), zif_Skein_div, arginfo_Skein_div, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "pow"), zif_Skein_pow, arginfo_Skein_pow, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "maximum"), zif_Skein_maximum, arginfo_Skein_maximum, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "less"), zif_Skein_less, arginfo_Skein_less, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "equal"), zif_Skein_equal, arginfo_Skein_equal, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "floor_divide"), zif_Skein_floor_divide, arginfo_Skein_floor_divide, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "remainder"), zif_Skein_remainder, arginfo_Skein_remainder, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "bitwise_and"), zif_Skein_bitwise_and, arginfo_Skein_bitwise_and, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "bitwise_or"), zif_Skein_bitwise_or, arginfo_Skein_bitwise_or, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "bitwise_xor"), zif_Skein_bitwise_xor, arginfo_Skein_bitwise_xor, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "bitwise_left_shift"), zif_Skein_bitwise_left_shift, arginfo_Skein_bitwise_left_shift, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "bitwise_right_shift"), zif_Skein_bitwise_right_shift, arginfo_Skein_bitwise_right_shift, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "where"), zif_Skein_where, arginfo_Skein_where, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "cast"), zif_Skein_cast, arginfo_Skein_cast, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "sum"), zif_Skein_sum, arginfo_Skein_sum, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "max"), zif_Skein_max, arginfo_Skein_max, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "prod"), zif_Skein_prod, arginfo_Skein_prod, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "matmul"), zif_Skein_matmul, arginfo_Skein_matmul, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "set_matmul_precision"), zif_Skein_set_matmul_precision, arginfo_Skein_set_matmul_precision, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "take"), zif_Skein_take, arginfo_Skein_take, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "full"), zif_Skein_full, arginfo_Skein_full, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "arange"), zif_Skein_arange, arginfo_Skein_arange, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "contiguous"), zif_Skein_contiguous, arginfo_Skein_contiguous, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "topk"), zif_Skein_topk, arginfo_Skein_topk, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "scatter_add"), zif_Skein_scatter_add, arginfo_Skein_scatter_add, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "shape_of"), zif_Skein_shape_of, arginfo_Skein_shape_of, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "rms_norm"), zif_Skein_rms_norm, arginfo_Skein_rms_norm, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "layer_norm"), zif_Skein_layer_norm, arginfo_Skein_layer_norm, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "softmax"), zif_Skein_softmax, arginfo_Skein_softmax, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "cross_entropy"), zif_Skein_cross_entropy, arginfo_Skein_cross_entropy, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "silu"), zif_Skein_silu, arginfo_Skein_silu, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "gelu"), zif_Skein_gelu, arginfo_Skein_gelu, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "softplus"), zif_Skein_softplus, arginfo_Skein_softplus, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "clamp"), zif_Skein_clamp, arginfo_Skein_clamp, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "rope"), zif_Skein_rope, arginfo_Skein_rope, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "rope_tables"), zif_Skein_rope_tables, arginfo_Skein_rope_tables, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "attention"), zif_Skein_attention, arginfo_Skein_attention, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "attention_kv"), zif_Skein_attention_kv, arginfo_Skein_attention_kv, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "set_rows"), zif_Skein_set_rows, arginfo_Skein_set_rows, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "gated_delta_rule"), zif_Skein_gated_delta_rule, arginfo_Skein_gated_delta_rule, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "shard"), zif_Skein_shard, arginfo_Skein_shard, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "scan_loop"), zif_Skein_scan_loop, arginfo_Skein_scan_loop, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "while_loop_op"), zif_Skein_while_loop_op, arginfo_Skein_while_loop_op, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "cond_op"), zif_Skein_cond_op, arginfo_Skein_cond_op, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "custom_vjp_op"), zif_Skein_custom_vjp_op, arginfo_Skein_custom_vjp_op, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "philox"), zif_Skein_philox, arginfo_Skein_philox, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tap"), zif_Skein_tap, arginfo_Skein_tap, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "eager"), zif_Skein_eager, arginfo_Skein_eager, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "adamw"), zif_Skein_adamw, arginfo_Skein_adamw, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "causal_conv1d"), zif_Skein_causal_conv1d, arginfo_Skein_causal_conv1d, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "quantized"), zif_Skein_quantized, arginfo_Skein_quantized, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "quantize_blocks"), zif_Skein_quantize_blocks, arginfo_Skein_quantize_blocks, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "dequantize_blocks"), zif_Skein_dequantize_blocks, arginfo_Skein_dequantize_blocks, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "quantize"), zif_Skein_quantize, arginfo_Skein_quantize, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "op_schema"), zif_Skein_op_schema, arginfo_Skein_op_schema, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "grad"), zif_Skein_grad, arginfo_Skein_grad, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "load"), zif_Skein_load, arginfo_Skein_load, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "save"), zif_Skein_save, arginfo_Skein_save, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tensors_info"), zif_Skein_tensors_info, arginfo_Skein_tensors_info, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "copy_into"), zif_Skein_copy_into, arginfo_Skein_copy_into, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "matmul_nbits"), zif_Skein_matmul_nbits, arginfo_Skein_matmul_nbits, 0, NULL, NULL)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Expression_methods[] = {
	ZEND_ME(Skein_Expression, __construct, arginfo_class_Skein_Expression___construct, ZEND_ACC_PROTECTED)
	ZEND_ME(Skein_Expression, of, arginfo_class_Skein_Expression_of, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_ME(Skein_Expression, getTensor, arginfo_class_Skein_Expression_getTensor, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, compute, arginfo_class_Skein_Expression_compute, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, computeInto, arginfo_class_Skein_Expression_computeInto, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, stats, arginfo_class_Skein_Expression_stats, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, value, arginfo_class_Skein_Expression_value, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, __toString, arginfo_class_Skein_Expression___toString, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, withInputs, arginfo_class_Skein_Expression_withInputs, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, offsetExists, arginfo_class_Skein_Expression_offsetExists, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, offsetGet, arginfo_class_Skein_Expression_offsetGet, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, offsetSet, arginfo_class_Skein_Expression_offsetSet, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Expression, offsetUnset, arginfo_class_Skein_Expression_offsetUnset, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Operation_methods[] = {
	ZEND_ME(Skein_Operation, __construct, arginfo_class_Skein_Operation___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Input_methods[] = {
	ZEND_ME(Skein_Input, __construct, arginfo_class_Skein_Input___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Parameter_methods[] = {
	ZEND_ME(Skein_Parameter, __construct, arginfo_class_Skein_Parameter___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Parameter, assign, arginfo_class_Skein_Parameter_assign, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Callback_methods[] = {
	ZEND_ME(Skein_Callback, __construct, arginfo_class_Skein_Callback___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Graph_methods[] = {
	ZEND_ME(Skein_Graph, __construct, arginfo_class_Skein_Graph___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, compute, arginfo_class_Skein_Graph_compute, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, computeInto, arginfo_class_Skein_Graph_computeInto, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withInputs, arginfo_class_Skein_Graph_withInputs, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withBackend, arginfo_class_Skein_Graph_withBackend, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, placement, arginfo_class_Skein_Graph_placement, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, stats, arginfo_class_Skein_Graph_stats, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, config, arginfo_class_Skein_Graph_config, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withContext, arginfo_class_Skein_Graph_withContext, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withMetadata, arginfo_class_Skein_Graph_withMetadata, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, eager, arginfo_class_Skein_Graph_eager, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, labels, arginfo_class_Skein_Graph_labels, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withTaps, arginfo_class_Skein_Graph_withTaps, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, findNonFinite, arginfo_class_Skein_Graph_findNonFinite, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withDimensions, arginfo_class_Skein_Graph_withDimensions, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withProject, arginfo_class_Skein_Graph_withProject, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, memory, arginfo_class_Skein_Graph_memory, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, reside, arginfo_class_Skein_Graph_reside, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Project_methods[] = {
	ZEND_ME(Skein_Project, __construct, arginfo_class_Skein_Project___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, holdWindow, arginfo_class_Skein_Project_holdWindow, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, setHoldWindow, arginfo_class_Skein_Project_setHoldWindow, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, open, arginfo_class_Skein_Project_open, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_ME(Skein_Project, save, arginfo_class_Skein_Project_save, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, folder, arginfo_class_Skein_Project_folder, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, models, arginfo_class_Skein_Project_models, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, movable, arginfo_class_Skein_Project_movable, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, cacheDir, arginfo_class_Skein_Project_cacheDir, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, default, arginfo_class_Skein_Project_default, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_ME(Skein_Project, setBudget, arginfo_class_Skein_Project_setBudget, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, setRunsPerRound, arginfo_class_Skein_Project_setRunsPerRound, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, attach, arginfo_class_Skein_Project_attach, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, load, arginfo_class_Skein_Project_load, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, memory, arginfo_class_Skein_Project_memory, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, explain, arginfo_class_Skein_Project_explain, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Context_methods[] = {
	ZEND_ME(Skein_Context, __construct, arginfo_class_Skein_Context___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withPriority, arginfo_class_Skein_Context_withPriority, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withMatmulPrecision, arginfo_class_Skein_Context_withMatmulPrecision, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withDeterministic, arginfo_class_Skein_Context_withDeterministic, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withFusedKernels, arginfo_class_Skein_Context_withFusedKernels, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withRequireKernels, arginfo_class_Skein_Context_withRequireKernels, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withBackend, arginfo_class_Skein_Context_withBackend, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withDevices, arginfo_class_Skein_Context_withDevices, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withWaiter, arginfo_class_Skein_Context_withWaiter, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, withBatching, arginfo_class_Skein_Context_withBatching, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, toArray, arginfo_class_Skein_Context_toArray, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Context, default, arginfo_class_Skein_Context_default, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_ME(Skein_Context, setDefault, arginfo_class_Skein_Context_setDefault, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_ME(Skein_Context, fromResolved, arginfo_class_Skein_Context_fromResolved, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC)
	ZEND_FE_END
};
