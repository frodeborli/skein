/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: fc7b0c2680a24091be8113aa8e9eebbc8687c801 */

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_setup_async, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, readableSuspendFn, Closure, 0)
	ZEND_ARG_OBJ_INFO_WITH_DEFAULT_VALUE(0, gatherSuspendFn, Closure, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_reset_async, 0, 0, IS_VOID, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_set_waiter, 0, 1, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO(0, waiter, IS_CALLABLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_waiter, 0, 0, IS_CALLABLE, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_defer_runs, 0, 1, _IS_BOOL, 0)
	ZEND_ARG_TYPE_INFO(0, on, _IS_BOOL, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_is_ready, 0, 1, _IS_BOOL, 0)
	ZEND_ARG_OBJ_INFO(0, t, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_ready, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, t, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_resident, 0, 1, _IS_BOOL, 0)
	ZEND_ARG_OBJ_INFO(0, t, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_backends, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

#define arginfo_Skein_devices arginfo_Skein_backends

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_numerics, 0, 2, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, numerics, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, target, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, prefer, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_devices_fingerprint, 0, 0, IS_STRING, 0)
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

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_quantize_blocks, 0, 2, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, x, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_dequantize_blocks, 0, 3, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, blocks, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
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

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Expression___construct, 0, 0, 1)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Closure|Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_VARIADIC_OBJ_TYPE_MASK(0, then, Closure|Skein\\Expression, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_operands, 0, 0, IS_VOID, 0)
	ZEND_ARG_VARIADIC_TYPE_INFO(1, args, IS_MIXED, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_of, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, start, Closure|Buffers\\TensorAggregate, MAY_BE_LONG|MAY_BE_DOUBLE|MAY_BE_BOOL|MAY_BE_STRING|MAY_BE_NULL, NULL)
	ZEND_ARG_VARIADIC_OBJ_TYPE_MASK(0, then, Closure|Skein\\Expression, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_getTensor, 0, 0, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_getDType, 0, 0, Buffers\\DType, 1)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_getShape, 0, 0, Buffers\\Shape, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_jsonSerialize, 0, 0, IS_NEVER, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_compute, 0, 0, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Expression_computeInto, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, out, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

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

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Expression_withOperands, 0, 1, Skein\\Expression, 0)
	ZEND_ARG_TYPE_INFO(0, operands, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Operation___construct, 0, 0, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Tensor___construct, 0, 0, 1)
	ZEND_ARG_OBJ_INFO(0, value, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Transpose___construct, 0, 0, 1)
	ZEND_ARG_OBJ_INFO(0, x, Buffers\\TensorAggregate, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, dim0, IS_LONG, 0, "-2")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, dim1, IS_LONG, 0, "-1")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Squeeze___construct, 0, 0, 2)
	ZEND_ARG_OBJ_INFO(0, x, Buffers\\TensorAggregate, 0)
	ZEND_ARG_TYPE_INFO(0, axis, IS_LONG, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Unsqueeze___construct arginfo_class_Skein_Squeeze___construct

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

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Quantized___construct, 0, 0, 3)
	ZEND_ARG_OBJ_INFO(0, bytes, Buffers\\Tensor, 0)
	ZEND_ARG_TYPE_INFO(0, format, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO(0, shape, IS_ARRAY, 0)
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

#define arginfo_class_Skein_Graph___toString arginfo_Skein_devices_fingerprint

#define arginfo_class_Skein_Graph_jsonSerialize arginfo_class_Skein_Expression_jsonSerialize

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_Project___construct, 0, 0, 0)
	ZEND_ARG_TYPE_MASK(0, devices, MAY_BE_ARRAY|MAY_BE_STRING, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, prefer, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, matmulPrecision, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, deterministic, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, fusedKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, requireKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, numerics, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, batching, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatch, IS_LONG, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatchTokens, IS_LONG, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, backend, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, placement, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, leaseTimeout, IS_DOUBLE, 0, "30.0")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, spill, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, movable, _IS_BOOL, 0, "false")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, cache, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, holdWindow, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, replan, _IS_BOOL, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_add, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rank, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_MASK(0, devices, MAY_BE_ARRAY|MAY_BE_STRING|MAY_BE_NULL, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, backend, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, placement, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, prefer, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, matmulPrecision, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, deterministic, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, fusedKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, requireKernels, _IS_BOOL, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, numerics, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, batching, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatch, IS_LONG, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, maxBatchTokens, IS_LONG, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, stages, IS_ARRAY, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, runsPerRound, IS_DOUBLE, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, replan, _IS_BOOL, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_TYPE_MASK_EX(arginfo_class_Skein_Project_compute, 0, 1, Buffers\\Tensor, MAY_BE_ARRAY)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_VARIADIC_TYPE_INFO(0, names, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_computeInto, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_OBJ_TYPE_MASK(0, into, Buffers\\Tensor, MAY_BE_ARRAY, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_prepare, 0, 2, Skein\\Call, 0)
	ZEND_ARG_OBJ_INFO(0, recipe, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, into, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_placement, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, into, IS_ARRAY, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_compile, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, outputs, IS_ARRAY, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_compileInBackground, 0, 1, Skein\\Compiling, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, outputs, IS_ARRAY, 1, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_readyInBackground, 0, 2, Skein\\Compiling, 0)
	ZEND_ARG_OBJ_INFO(0, recipe, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, into, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, runs, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_stats, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_leave, 0, 1, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project_plan arginfo_class_Skein_Project_stats

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_replay, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_MASK(0, plan, MAY_BE_ARRAY|MAY_BE_STRING, NULL)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, replan, _IS_BOOL, 0, "false")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_memory, 0, 0, IS_ARRAY, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_reside, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, 0, NULL)
	ZEND_ARG_TYPE_INFO(0, where, IS_STRING, 0)
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project_settings arginfo_class_Skein_Project_memory

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Project_explain, 0, 0, IS_STRING, 0)
	ZEND_ARG_OBJ_TYPE_MASK(0, recipe, Skein\\Graph|Skein\\Expression, MAY_BE_NULL, "null")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Project___toString arginfo_Skein_devices_fingerprint

#define arginfo_class_Skein_Project_jsonSerialize arginfo_class_Skein_Expression_jsonSerialize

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

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_class_Skein_Project_load, 0, 1, Skein\\models\\CausalLM, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, name, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, rank, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, devices, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

#define arginfo_class_Skein_Compiling___construct arginfo_class_Skein_Operation___construct

#define arginfo_class_Skein_Compiling_done arginfo_class_Skein_Project_movable

#define arginfo_class_Skein_Compiling_wait arginfo_Skein_reset_async

#define arginfo_class_Skein_Compiling_cancel arginfo_Skein_reset_async

#define arginfo_class_Skein_Call___construct arginfo_class_Skein_Operation___construct

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_class_Skein_Call_run, 0, 0, IS_VOID, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_setup_async);
ZEND_FUNCTION(Skein_reset_async);
ZEND_FUNCTION(Skein_set_waiter);
ZEND_FUNCTION(Skein_waiter);
ZEND_FUNCTION(Skein_defer_runs);
ZEND_FUNCTION(Skein_ready);
ZEND_FUNCTION(Skein_is_ready);
ZEND_FUNCTION(Skein_resident);
ZEND_FUNCTION(Skein_backends);
ZEND_FUNCTION(Skein_devices);
ZEND_FUNCTION(Skein_numerics);
ZEND_FUNCTION(Skein_devices_fingerprint);
ZEND_FUNCTION(Skein_tap);
ZEND_FUNCTION(Skein_eager);
ZEND_FUNCTION(Skein_quantize_blocks);
ZEND_FUNCTION(Skein_dequantize_blocks);
ZEND_FUNCTION(Skein_op_schema);
ZEND_FUNCTION(Skein_grad);
ZEND_FUNCTION(Skein_load);
ZEND_FUNCTION(Skein_save);
ZEND_FUNCTION(Skein_tensors_info);
ZEND_FUNCTION(Skein_copy_into);
ZEND_METHOD(Skein_Expression, __construct);
ZEND_METHOD(Skein_Expression, operands);
ZEND_METHOD(Skein_Expression, of);
ZEND_METHOD(Skein_Expression, getTensor);
ZEND_METHOD(Skein_Expression, getDType);
ZEND_METHOD(Skein_Expression, getShape);
ZEND_METHOD(Skein_Expression, jsonSerialize);
ZEND_METHOD(Skein_Expression, compute);
ZEND_METHOD(Skein_Expression, computeInto);
ZEND_METHOD(Skein_Expression, value);
ZEND_METHOD(Skein_Expression, __toString);
ZEND_METHOD(Skein_Expression, withInputs);
ZEND_METHOD(Skein_Expression, offsetExists);
ZEND_METHOD(Skein_Expression, offsetGet);
ZEND_METHOD(Skein_Expression, offsetSet);
ZEND_METHOD(Skein_Expression, offsetUnset);
ZEND_METHOD(Skein_Expression, withOperands);
ZEND_METHOD(Skein_Operation, __construct);
ZEND_METHOD(Skein_Tensor, __construct);
ZEND_METHOD(Skein_Transpose, __construct);
ZEND_METHOD(Skein_Squeeze, __construct);
ZEND_METHOD(Skein_Unsqueeze, __construct);
ZEND_METHOD(Skein_Input, __construct);
ZEND_METHOD(Skein_Parameter, __construct);
ZEND_METHOD(Skein_Parameter, assign);
ZEND_METHOD(Skein_Quantized, __construct);
ZEND_METHOD(Skein_Callback, __construct);
ZEND_METHOD(Skein_Graph, __construct);
ZEND_METHOD(Skein_Graph, compute);
ZEND_METHOD(Skein_Graph, computeInto);
ZEND_METHOD(Skein_Graph, withInputs);
ZEND_METHOD(Skein_Graph, withMetadata);
ZEND_METHOD(Skein_Graph, eager);
ZEND_METHOD(Skein_Graph, labels);
ZEND_METHOD(Skein_Graph, withTaps);
ZEND_METHOD(Skein_Graph, findNonFinite);
ZEND_METHOD(Skein_Graph, withDimensions);
ZEND_METHOD(Skein_Graph, __toString);
ZEND_METHOD(Skein_Graph, jsonSerialize);
ZEND_METHOD(Skein_Project, __construct);
ZEND_METHOD(Skein_Project, add);
ZEND_METHOD(Skein_Project, compute);
ZEND_METHOD(Skein_Project, computeInto);
ZEND_METHOD(Skein_Project, prepare);
ZEND_METHOD(Skein_Project, placement);
ZEND_METHOD(Skein_Project, compile);
ZEND_METHOD(Skein_Project, compileInBackground);
ZEND_METHOD(Skein_Project, readyInBackground);
ZEND_METHOD(Skein_Project, stats);
ZEND_METHOD(Skein_Project, leave);
ZEND_METHOD(Skein_Project, plan);
ZEND_METHOD(Skein_Project, replay);
ZEND_METHOD(Skein_Project, memory);
ZEND_METHOD(Skein_Project, reside);
ZEND_METHOD(Skein_Project, settings);
ZEND_METHOD(Skein_Project, explain);
ZEND_METHOD(Skein_Project, __toString);
ZEND_METHOD(Skein_Project, jsonSerialize);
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
ZEND_METHOD(Skein_Project, load);
ZEND_METHOD(Skein_Compiling, __construct);
ZEND_METHOD(Skein_Compiling, done);
ZEND_METHOD(Skein_Compiling, wait);
ZEND_METHOD(Skein_Compiling, cancel);
ZEND_METHOD(Skein_Call, __construct);
ZEND_METHOD(Skein_Call, run);

static const zend_function_entry ext_functions[] = {
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "setup_async"), zif_Skein_setup_async, arginfo_Skein_setup_async, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "setup_async"), zif_Skein_setup_async, arginfo_Skein_setup_async, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "reset_async"), zif_Skein_reset_async, arginfo_Skein_reset_async, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "reset_async"), zif_Skein_reset_async, arginfo_Skein_reset_async, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "set_waiter"), zif_Skein_set_waiter, arginfo_Skein_set_waiter, ZEND_ACC_DEPRECATED, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "set_waiter"), zif_Skein_set_waiter, arginfo_Skein_set_waiter, ZEND_ACC_DEPRECATED)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "waiter"), zif_Skein_waiter, arginfo_Skein_waiter, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "waiter"), zif_Skein_waiter, arginfo_Skein_waiter, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "defer_runs"), zif_Skein_defer_runs, arginfo_Skein_defer_runs, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "defer_runs"), zif_Skein_defer_runs, arginfo_Skein_defer_runs, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "ready"), zif_Skein_ready, arginfo_Skein_ready, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "ready"), zif_Skein_ready, arginfo_Skein_ready, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "is_ready"), zif_Skein_is_ready, arginfo_Skein_is_ready, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "is_ready"), zif_Skein_is_ready, arginfo_Skein_is_ready, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "resident"), zif_Skein_resident, arginfo_Skein_resident, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "resident"), zif_Skein_resident, arginfo_Skein_resident, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "backends"), zif_Skein_backends, arginfo_Skein_backends, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "backends"), zif_Skein_backends, arginfo_Skein_backends, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices"), zif_Skein_devices, arginfo_Skein_devices, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices"), zif_Skein_devices, arginfo_Skein_devices, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "numerics"), zif_Skein_numerics, arginfo_Skein_numerics, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "numerics"), zif_Skein_numerics, arginfo_Skein_numerics, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices_fingerprint"), zif_Skein_devices_fingerprint, arginfo_Skein_devices_fingerprint, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "devices_fingerprint"), zif_Skein_devices_fingerprint, arginfo_Skein_devices_fingerprint, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tap"), zif_Skein_tap, arginfo_Skein_tap, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tap"), zif_Skein_tap, arginfo_Skein_tap, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "eager"), zif_Skein_eager, arginfo_Skein_eager, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "eager"), zif_Skein_eager, arginfo_Skein_eager, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "quantize_blocks"), zif_Skein_quantize_blocks, arginfo_Skein_quantize_blocks, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "quantize_blocks"), zif_Skein_quantize_blocks, arginfo_Skein_quantize_blocks, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "dequantize_blocks"), zif_Skein_dequantize_blocks, arginfo_Skein_dequantize_blocks, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "dequantize_blocks"), zif_Skein_dequantize_blocks, arginfo_Skein_dequantize_blocks, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "op_schema"), zif_Skein_op_schema, arginfo_Skein_op_schema, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "op_schema"), zif_Skein_op_schema, arginfo_Skein_op_schema, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "grad"), zif_Skein_grad, arginfo_Skein_grad, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "grad"), zif_Skein_grad, arginfo_Skein_grad, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "load"), zif_Skein_load, arginfo_Skein_load, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "load"), zif_Skein_load, arginfo_Skein_load, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "save"), zif_Skein_save, arginfo_Skein_save, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "save"), zif_Skein_save, arginfo_Skein_save, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tensors_info"), zif_Skein_tensors_info, arginfo_Skein_tensors_info, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "tensors_info"), zif_Skein_tensors_info, arginfo_Skein_tensors_info, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "copy_into"), zif_Skein_copy_into, arginfo_Skein_copy_into, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein", "copy_into"), zif_Skein_copy_into, arginfo_Skein_copy_into, 0)
#endif
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Expression_methods[] = {
	ZEND_ME(Skein_Expression, __construct, arginfo_class_Skein_Expression___construct, ZEND_ACC_PROTECTED)
	ZEND_ME(Skein_Expression, operands, arginfo_class_Skein_Expression_operands, ZEND_ACC_PROTECTED|ZEND_ACC_STATIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, of, arginfo_class_Skein_Expression_of, ZEND_ACC_PUBLIC|ZEND_ACC_STATIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, getTensor, arginfo_class_Skein_Expression_getTensor, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, getDType, arginfo_class_Skein_Expression_getDType, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, getShape, arginfo_class_Skein_Expression_getShape, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, jsonSerialize, arginfo_class_Skein_Expression_jsonSerialize, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, compute, arginfo_class_Skein_Expression_compute, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, computeInto, arginfo_class_Skein_Expression_computeInto, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, value, arginfo_class_Skein_Expression_value, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, __toString, arginfo_class_Skein_Expression___toString, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, withInputs, arginfo_class_Skein_Expression_withInputs, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, offsetExists, arginfo_class_Skein_Expression_offsetExists, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, offsetGet, arginfo_class_Skein_Expression_offsetGet, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, offsetSet, arginfo_class_Skein_Expression_offsetSet, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, offsetUnset, arginfo_class_Skein_Expression_offsetUnset, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_ME(Skein_Expression, withOperands, arginfo_class_Skein_Expression_withOperands, ZEND_ACC_PUBLIC|ZEND_ACC_FINAL)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Operation_methods[] = {
	ZEND_ME(Skein_Operation, __construct, arginfo_class_Skein_Operation___construct, ZEND_ACC_PRIVATE)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Tensor_methods[] = {
	ZEND_ME(Skein_Tensor, __construct, arginfo_class_Skein_Tensor___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Transpose_methods[] = {
	ZEND_ME(Skein_Transpose, __construct, arginfo_class_Skein_Transpose___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Squeeze_methods[] = {
	ZEND_ME(Skein_Squeeze, __construct, arginfo_class_Skein_Squeeze___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Unsqueeze_methods[] = {
	ZEND_ME(Skein_Unsqueeze, __construct, arginfo_class_Skein_Unsqueeze___construct, ZEND_ACC_PUBLIC)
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

static const zend_function_entry class_Skein_Quantized_methods[] = {
	ZEND_ME(Skein_Quantized, __construct, arginfo_class_Skein_Quantized___construct, ZEND_ACC_PUBLIC)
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
	ZEND_ME(Skein_Graph, withMetadata, arginfo_class_Skein_Graph_withMetadata, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, eager, arginfo_class_Skein_Graph_eager, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, labels, arginfo_class_Skein_Graph_labels, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withTaps, arginfo_class_Skein_Graph_withTaps, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, findNonFinite, arginfo_class_Skein_Graph_findNonFinite, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, withDimensions, arginfo_class_Skein_Graph_withDimensions, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, __toString, arginfo_class_Skein_Graph___toString, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Graph, jsonSerialize, arginfo_class_Skein_Graph_jsonSerialize, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Project_methods[] = {
	ZEND_ME(Skein_Project, __construct, arginfo_class_Skein_Project___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, add, arginfo_class_Skein_Project_add, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, compute, arginfo_class_Skein_Project_compute, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, computeInto, arginfo_class_Skein_Project_computeInto, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, prepare, arginfo_class_Skein_Project_prepare, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, placement, arginfo_class_Skein_Project_placement, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, compile, arginfo_class_Skein_Project_compile, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, compileInBackground, arginfo_class_Skein_Project_compileInBackground, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, readyInBackground, arginfo_class_Skein_Project_readyInBackground, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, stats, arginfo_class_Skein_Project_stats, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, leave, arginfo_class_Skein_Project_leave, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, plan, arginfo_class_Skein_Project_plan, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, replay, arginfo_class_Skein_Project_replay, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, memory, arginfo_class_Skein_Project_memory, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, reside, arginfo_class_Skein_Project_reside, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, settings, arginfo_class_Skein_Project_settings, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, explain, arginfo_class_Skein_Project_explain, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, __toString, arginfo_class_Skein_Project___toString, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Project, jsonSerialize, arginfo_class_Skein_Project_jsonSerialize, ZEND_ACC_PUBLIC)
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
	ZEND_ME(Skein_Project, load, arginfo_class_Skein_Project_load, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Compiling_methods[] = {
	ZEND_ME(Skein_Compiling, __construct, arginfo_class_Skein_Compiling___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Compiling, done, arginfo_class_Skein_Compiling_done, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Compiling, wait, arginfo_class_Skein_Compiling_wait, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Compiling, cancel, arginfo_class_Skein_Compiling_cancel, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_Call_methods[] = {
	ZEND_ME(Skein_Call, __construct, arginfo_class_Skein_Call___construct, ZEND_ACC_PUBLIC)
	ZEND_ME(Skein_Call, run, arginfo_class_Skein_Call_run, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};
