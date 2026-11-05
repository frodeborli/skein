/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: 5c13ac4e8506606453addb3164881f22141b5ae2 */

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_onnx_available, 0, 0, _IS_BOOL, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_onnx_info, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_onnx_load, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, providers, IS_ARRAY, 0, "[\'cpu\']")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_onnx_save, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
ZEND_END_ARG_INFO()

#define arginfo_Skein_onnx_cuda_info arginfo_Skein_onnx_info

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_onnx_copy_into, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, dst, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, src, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_onnx__freeze, 0, 1, Buffers\\Tensor, 0)
	ZEND_ARG_OBJ_INFO(0, t, Buffers\\Tensor, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_onnx_CudaDevice___construct, 0, 0, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, id, IS_LONG, 0, "0")
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_onnx_available);
ZEND_FUNCTION(Skein_onnx_info);
ZEND_FUNCTION(Skein_onnx_load);
ZEND_FUNCTION(Skein_onnx_save);
ZEND_FUNCTION(Skein_onnx_cuda_info);
ZEND_FUNCTION(Skein_onnx_copy_into);
ZEND_FUNCTION(Skein_onnx__freeze);
ZEND_METHOD(Skein_onnx_CudaDevice, __construct);

static const zend_function_entry ext_functions[] = {
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "available"), zif_Skein_onnx_available, arginfo_Skein_onnx_available, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "info"), zif_Skein_onnx_info, arginfo_Skein_onnx_info, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "load"), zif_Skein_onnx_load, arginfo_Skein_onnx_load, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "save"), zif_Skein_onnx_save, arginfo_Skein_onnx_save, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "cuda_info"), zif_Skein_onnx_cuda_info, arginfo_Skein_onnx_cuda_info, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "copy_into"), zif_Skein_onnx_copy_into, arginfo_Skein_onnx_copy_into, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "_freeze"), zif_Skein_onnx__freeze, arginfo_Skein_onnx__freeze, 0, NULL, NULL)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_onnx_CudaDevice_methods[] = {
	ZEND_ME(Skein_onnx_CudaDevice, __construct, arginfo_class_Skein_onnx_CudaDevice___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};
