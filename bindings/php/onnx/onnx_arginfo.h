/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: 8bc3a1114581761dd214739c13d51d5095b64aaa */

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_onnx_load, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_onnx_save, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_onnx_load);
ZEND_FUNCTION(Skein_onnx_save);

static const zend_function_entry ext_functions[] = {
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "load"), zif_Skein_onnx_load, arginfo_Skein_onnx_load, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "load"), zif_Skein_onnx_load, arginfo_Skein_onnx_load, 0)
#endif
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "save"), zif_Skein_onnx_save, arginfo_Skein_onnx_save, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\onnx", "save"), zif_Skein_onnx_save, arginfo_Skein_onnx_save, 0)
#endif
	ZEND_FE_END
};
