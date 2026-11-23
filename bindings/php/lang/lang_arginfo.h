/* This is a generated file, edit the .stub.php file instead.
 * Stub hash: 399d85dba6205738f48d673cb67775ffedeb01d9 */

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_lang_build, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, args, IS_ARRAY, 0, "[]")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, source, IS_STRING, 1, "null")
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, options, IS_ARRAY, 0, "[]")
ZEND_END_ARG_INFO()

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(arginfo_Skein_lang_signatures, 0, 1, IS_ARRAY, 0)
	ZEND_ARG_TYPE_INFO(0, path, IS_STRING, 0)
	ZEND_ARG_TYPE_INFO_WITH_DEFAULT_VALUE(0, source, IS_STRING, 1, "null")
ZEND_END_ARG_INFO()

ZEND_FUNCTION(Skein_lang_build);
ZEND_FUNCTION(Skein_lang_signatures);

static const zend_function_entry ext_functions[] = {
#if (PHP_VERSION_ID >= 80400)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\lang", "build"), zif_Skein_lang_build, arginfo_Skein_lang_build, 0, NULL, NULL)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\lang", "signatures"), zif_Skein_lang_signatures, arginfo_Skein_lang_signatures, 0, NULL, NULL)
#else
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\lang", "build"), zif_Skein_lang_build, arginfo_Skein_lang_build, 0)
	ZEND_RAW_FENTRY(ZEND_NS_NAME("Skein\\lang", "signatures"), zif_Skein_lang_signatures, arginfo_Skein_lang_signatures, 0)
#endif
	ZEND_FE_END
};
