/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: 656e7e827e1f38a06a902a5608ef7da59c504cdf */

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_iree_stablehlo, 0, 1, IS_STRING, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, checks, _IS_BOOL, 0, "true")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_iree_devices, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_iree_compile, 0, 2, IS_VOID, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, target, IS_STRING, 0, "\'cpu\'")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_OBJ_INFO_EX(arginfo_Skein_iree_load, 0, 1, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_iree_fingerprint, 0, 0, IS_STRING, 0)
ZEND_END_ARG_INFO()

#define arginfo_Skein_iree_info arginfo_Skein_iree_devices

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_iree_placement, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_OBJ_INFO(0, graph, Skein\\Graph, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, inputs, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_INFO_EX(arginfo_class_Skein_iree_Device___construct, 0, 0, 1)
	ZEND_ARG_TYPE_INFO(0, name, IS_STRING, 0)
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_iree_stablehlo);
ZEND_FUNCTION(Skein_iree_devices);
ZEND_FUNCTION(Skein_iree_compile);
ZEND_FUNCTION(Skein_iree_load);
ZEND_FUNCTION(Skein_iree_fingerprint);
ZEND_FUNCTION(Skein_iree_info);
ZEND_FUNCTION(Skein_iree_placement);
ZEND_METHOD(Skein_iree_Device, __construct);

static const zend_function_entry ext_functions[] = {
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "stablehlo"), zif_Skein_iree_stablehlo, arginfo_Skein_iree_stablehlo, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "devices"), zif_Skein_iree_devices, arginfo_Skein_iree_devices, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "compile"), zif_Skein_iree_compile, arginfo_Skein_iree_compile, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "load"), zif_Skein_iree_load, arginfo_Skein_iree_load, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "fingerprint"), zif_Skein_iree_fingerprint, arginfo_Skein_iree_fingerprint, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "info"), zif_Skein_iree_info, arginfo_Skein_iree_info, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\iree", "placement"), zif_Skein_iree_placement, arginfo_Skein_iree_placement, 0, NULL, NULL)
	ZEND_FE_END
};

static const zend_function_entry class_Skein_iree_Device_methods[] = {
	ZEND_ME(Skein_iree_Device, __construct, arginfo_class_Skein_iree_Device___construct, ZEND_ACC_PUBLIC)
	ZEND_FE_END
};
