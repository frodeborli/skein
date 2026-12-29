// SPDX-License-Identifier: MIT OR Apache-2.0
/* The module: INI settings, the libskein context of the thread, errors, backends(). */
#include "php_skein.h"
#include "ext/standard/info.h"
#include "ext/spl/spl_exceptions.h"
#include "zend_exceptions.h"
#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#endif
#include "ext/json/php_json.h"
#include "skein_arginfo.h"
#include "onnx/onnx.h"
#include "lang/lang.h"

ZEND_DECLARE_MODULE_GLOBALS(skein)

const char *const ps_op_names[PS_OP_COUNT] = {
#define X(c, n) n,
	PS_OPS(X)
#undef X
};

PHP_INI_BEGIN()
	PHP_INI_ENTRY("skein.plugins", "", PHP_INI_SYSTEM, NULL)
	PHP_INI_ENTRY("skein.pjrt_plugin", "", PHP_INI_SYSTEM, NULL)   /* the PJRT plugin of the pjrt backend (SKEIN_PJRT_PLUGIN): XLA's xla_cuda_plugin.so */
	PHP_INI_ENTRY("skein.profile", "", PHP_INI_SYSTEM, NULL)
PHP_INI_END()

static void ptr_dtor_none(zval *z) { (void)z; }

static PHP_GINIT_FUNCTION(skein)
{
#if defined(ZTS) && defined(COMPILE_DL_SKEIN)
	ZEND_TSRMLS_CACHE_UPDATE();
#endif
	memset(skein_globals, 0, sizeof(*skein_globals));
	zend_hash_init(&skein_globals->leaves, 64, NULL, ptr_dtor_none, 1);
	ZVAL_UNDEF(&skein_globals->waiter);
	ZVAL_UNDEF(&skein_globals->gather);
	ZVAL_UNDEF(&skein_globals->default_project);
}

static PHP_GSHUTDOWN_FUNCTION(skein)
{
	if (skein_globals->ctx) sk_context_release(skein_globals->ctx);
	skein_globals->ctx = NULL;
	zend_hash_destroy(&skein_globals->leaves);
}

/* The context of this thread, made on first use: the plugins named by skein.plugins (a list separated by ':'; files or directories)
 * or SKEIN_PLUGIN_PATH are loaded once per process. */
/* warnings and notices of libskein and its plugins (a placement planned again, a device left out) */
static void ps_hint(void *user, sk_hint_level level, const char *code, const char *message, const char *file, int32_t line)
{
	(void)user; (void)code; (void)file; (void)line;
	if (level == SK_HINT_WARNING) php_error_docref(NULL, E_WARNING, "%s", message);
	else if (level == SK_HINT_INFO) php_error_docref(NULL, E_NOTICE, "%s", message);
	else if (isatty(2)) fprintf(stderr, "skein: %s\n", message);   /* (SK_HINT_HINT, as skein.h says: stderr when it is a terminal) */
}

sk_context *ps_ctx(void)
{
	if (!PSG(ctx)) {
		sk_context_options o;
		const char *ini = INI_STR("skein.plugins");
		char *copy = NULL;
		const char *paths[33];
		int n = 0;

		memset(&o, 0, sizeof o);
		o.struct_size = sizeof o;
		o.hint = ps_hint;
		if (ini && *ini) {
			char *save = NULL, *tok;

			copy = estrdup(ini);
			for (tok = strtok_r(copy, ":", &save); tok && n < 32; tok = strtok_r(NULL, ":", &save)) paths[n++] = tok;
			paths[n] = NULL;
			o.plugin_paths = paths;
		}
		if (sk_context_create(&o, &PSG(ctx)) != SK_OK) {
			if (copy) efree(copy);
			zend_error_noreturn(E_CORE_ERROR, "skein: cannot create the libskein context: %s", sk_last_error()->message);
		}
		if (copy) efree(copy);
		for (int i = 0; i < PS_OP_COUNT; i++) {
			if (sk_op_lookup(PSG(ctx), ps_op_names[i], &PSG(ops)[i]) != SK_OK) PSG(ops)[i] = -1;
		}
	}
	return PSG(ctx);
}

zend_class_entry *ps_ce_does_not_fit;

/* Skein\DoesNotFitException: the plan does not fit the devices; $breakdown is sk_error.detail decoded */
static void throw_does_not_fit(const char *msg, const char *detail)
{
	zval ex, bd;

	object_init_ex(&ex, ps_ce_does_not_fit);
	zend_update_property_string(zend_ce_error, Z_OBJ(ex), "message", sizeof("message") - 1, msg && *msg ? msg : "The program does not fit the devices");
	zend_update_property_long(zend_ce_error, Z_OBJ(ex), "code", sizeof("code") - 1, SK_E_DOES_NOT_FIT);
	ZVAL_UNDEF(&bd);
	if (detail) php_json_decode_ex(&bd, detail, strlen(detail), PHP_JSON_OBJECT_AS_ARRAY, 64);
	if (Z_TYPE(bd) != IS_ARRAY) { zval_ptr_dtor(&bd); array_init(&bd); }
	zend_update_property(ps_ce_does_not_fit, Z_OBJ(ex), "breakdown", sizeof("breakdown") - 1, &bd);
	zval_ptr_dtor(&bd);
	zend_throw_exception_object(&ex);
}

void ps_throw_status(sk_status st, const char *msg)
{
	zend_class_entry *ce;

	if (EG(exception)) return;   /* a PHP callback (a decomposition) threw: that is the error */
	switch (st) {
	case SK_E_TYPE: ce = zend_ce_type_error; break;
	case SK_E_VALUE: case SK_E_SHAPE: case SK_E_UNBOUND: case SK_E_INVALID_ARGUMENT: case SK_E_DOES_NOT_FIT: ce = zend_ce_value_error; break;
	case SK_E_BACKEND: case SK_E_DEVICE: case SK_E_IO: case SK_E_OUT_OF_MEMORY: ce = spl_ce_RuntimeException; break;
	default: ce = zend_ce_error; break;   /* (SK_E_UNSUPPORTED too: an operation that cannot be done, not a bad value) */
	}
	if (st == SK_E_VALUE && msg && !strcmp(msg, SK_MSG_MODULO_BY_ZERO)) ce = zend_ce_division_by_zero_error;   /* (PHP's classes for its own errors) */
	if (st == SK_E_VALUE && msg && !strcmp(msg, SK_MSG_NEGATIVE_SHIFT)) ce = zend_ce_arithmetic_error;
	zend_throw_exception(ce, msg && *msg ? msg : "libskein reported an error", (zend_long)st);   /* (the code is libskein's status: Skein\E_UNSUPPORTED, Skein\E_OUT_OF_MEMORY ...) */
}

/* foreach over an Expression, a Graph or a Project: not iterable, the right tool named */
zend_object_iterator *ps_not_iterable(zend_class_entry *ce, zval *object, int by_ref)
{
	(void)object; (void)by_ref;
	if (instanceof_function(ce, ps_ce_graph)) zend_throw_error(NULL, "A Graph is not iterable: its ->outputs are its results by name");
	else if (instanceof_function(ce, ps_ce_project)) zend_throw_error(NULL, "A Project is not iterable: explain() describes it");
	else zend_throw_error(NULL, "An Expression is not iterable: iterate $e->getTensor(), its numbers");
	return NULL;
}

void ps_throw(void)
{
	const sk_error *e = sk_last_error();

	if (e->status == SK_E_DOES_NOT_FIT && !EG(exception)) { throw_does_not_fit(e->message, e->detail); return; }
	ps_throw_status(e->status == SK_OK ? SK_E_INTERNAL : e->status, e->message);
}

PHP_FUNCTION(Skein_devices_fingerprint)
{
	char *s = NULL;

	ZEND_PARSE_PARAMETERS_NONE();
	if (sk_devices_fingerprint(ps_ctx(), &s) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETVAL_STRING(s);
	sk_free_string(s);
}

PHP_FUNCTION(Skein_numerics)
{
	char *num, *target, *prefer = NULL;
	size_t num_len, target_len, prefer_len = 0;
	const char *out = NULL;

	ZEND_PARSE_PARAMETERS_START(2, 3)
		Z_PARAM_STRING(num, num_len)
		Z_PARAM_STRING(target, target_len)
		Z_PARAM_OPTIONAL
		Z_PARAM_STRING_OR_NULL(prefer, prefer_len)
	ZEND_PARSE_PARAMETERS_END();
	(void)ps_ctx();   /* (the backends loaded) */
	if (sk_numerics_resolved(num, prefer, target, &out) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETURN_STRING(out);
}

PHP_FUNCTION(Skein_devices)
{
	const sk_device_info *devs;
	size_t n;

	ZEND_PARSE_PARAMETERS_NONE();
	if (sk_devices(ps_ctx(), &devs, &n) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	array_init(return_value);
	for (size_t i = 0; i < n; i++) {
		zval d;

		array_init(&d);
		add_assoc_string(&d, "backend", devs[i].backend);
		add_assoc_string(&d, "name", devs[i].name);
		add_assoc_string(&d, "physical_id", devs[i].physical_id ? devs[i].physical_id : "");
		add_assoc_long(&d, "memory_bytes", (zend_long)devs[i].memory_bytes);
		add_assoc_bool(&d, "host_accessible", devs[i].host_accessible);
		add_assoc_string(&d, "kind", devs[i].kind ? devs[i].kind : "");
		add_assoc_long(&d, "free_memory", (zend_long)devs[i].free_memory_bytes);
		add_assoc_bool(&d, "default", devs[i].is_default);   /* (cleanup 8b) the device libskein picks for its backend */
		add_assoc_bool(&d, "preferred", devs[i].is_preferred);   /* (cleanup 9) the device libskein picks where nothing is named */
		add_assoc_bool(&d, "deferred_runs", devs[i].deferred_runs);   /* (cleanup 8c) a run whose results stay there returns once queued */
		add_next_index_zval(return_value, &d);
	}
}

PHP_FUNCTION(Skein_backends)
{
	const sk_device_info *devs;
	size_t n, nb;
	const char *const *names;

	ZEND_PARSE_PARAMETERS_NONE();
	if (sk_backends(ps_ctx(), &names, &nb) != SK_OK || sk_devices(ps_ctx(), &devs, &n) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	array_init(return_value);
	for (size_t b = 0; b < nb; b++) {
		zval list;

		array_init(&list);
		for (size_t i = 0; i < n; i++) if (!strcmp(devs[i].backend, names[b])) add_next_index_string(&list, devs[i].name);
		add_assoc_zval(return_value, names[b], &list);
	}
}

PHP_MINIT_FUNCTION(skein)
{
	/* (cleanup) the status a Skein exception carries as its code, for the callers that tell a failure to fit or run from a bug */
	REGISTER_NS_LONG_CONSTANT("Skein", "E_UNSUPPORTED", SK_E_UNSUPPORTED, CONST_PERSISTENT);
	REGISTER_NS_LONG_CONSTANT("Skein", "E_OUT_OF_MEMORY", SK_E_OUT_OF_MEMORY, CONST_PERSISTENT);
	{
		zend_class_entry ce;
		zval empty;

		INIT_CLASS_ENTRY(ce, "Skein\\DoesNotFitException", NULL);
		ps_ce_does_not_fit = zend_register_internal_class_ex(&ce, zend_ce_value_error);
		ZVAL_EMPTY_ARRAY(&empty);
		zend_declare_typed_property(ps_ce_does_not_fit, zend_string_init_interned("breakdown", sizeof("breakdown") - 1, 1), &empty, ZEND_ACC_PUBLIC, NULL, (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY));
	}
	/* (0.1.0-beta1) ext-buffers' API only grows: a later version keeps every function and meaning of the earlier ones and appends fields. skein
	 * runs against API 3 or later; the functions of API 4 (host copies of device results) are looked up here, not linked, so that it also loads
	 * with API 3, where the default project keeps to the reference backend (its results stay in host memory, which PHP reads) */
	if (buffers_api_version() < 3) {
		zend_error(E_CORE_ERROR, "skein needs ext-buffers API 3 or later, found %d: update ext-buffers", buffers_api_version());
		return FAILURE;
	}
	memset(&ps_b4, 0, sizeof ps_b4);
#ifndef _WIN32
	if (buffers_api_version() >= 4) {
		ps_b4.register_host_access = (zend_result (*)(zend_class_entry *, buffers_host_copy_fn))dlsym(RTLD_DEFAULT, "buffers_register_host_access");
		ps_b4.invalidate = (void (*)(zend_object *))dlsym(RTLD_DEFAULT, "buffers_buffer_invalidate_host_copy");
		ps_b4.uploaded = (void (*)(zend_object *))dlsym(RTLD_DEFAULT, "buffers_buffer_host_copy_uploaded");
		ps_b4.copies = (uint64_t (*)(zend_object *))dlsym(RTLD_DEFAULT, "buffers_buffer_host_copies");
	}
#endif
	if (!ps_b4.register_host_access || !ps_b4.invalidate || !ps_b4.uploaded || !ps_b4.copies) {
		memset(&ps_b4, 0, sizeof ps_b4);
		sk_default_device_off("ext-buffers API 3: PHP cannot read results on a device, so the default project runs on the reference backend; ext-buffers 0.2.0-beta2 (API 4) lifts this");
	}
	if (buffers_api_version() >= 6) ps_residency_register();
	if (sk_abi_version() != SKEIN_ABI_VERSION) {
		zend_error(E_CORE_ERROR, "skein was built for libskein ABI %d, found %u", SKEIN_ABI_VERSION, sk_abi_version());
		return FAILURE;
	}
	REGISTER_INI_ENTRIES();
	{
		const char *pj = INI_STR("skein.pjrt_plugin");
		if (pj && *pj) setenv("SKEIN_PJRT_PLUGIN", pj, 1);   /* (the pjrt backend reads it when it first loads its plugin) */
	}
	ps_expr_minit();
	ps_fn_minit();
	ps_graph_minit();
	ps_project_minit();
	ps_onnx_minit();
	ps_lang_minit();
	ps_ggml_minit();
	return SUCCESS;
}

PHP_MSHUTDOWN_FUNCTION(skein)
{
	/* the plans (which hold device memory) go with the context, then the backends release their devices and runtimes */
	if (PSG(ctx)) { sk_context_release(PSG(ctx)); PSG(ctx) = NULL; }
	sk_shutdown();
	ps_onnx_mshutdown();
	ps_lang_mshutdown();
	UNREGISTER_INI_ENTRIES();
	return SUCCESS;
}

PHP_RINIT_FUNCTION(skein)
{
#if defined(ZTS) && defined(COMPILE_DL_SKEIN)
	ZEND_TSRMLS_CACHE_UPDATE();
#endif
	ps_callbacks_rinit();
	zend_hash_init(&PSG(snapshots), 8, NULL, NULL, 0);   /* (Tensor -> the DLPack tensor of its latest snapshot's leaf, not counted) */
	PSG(snapshots_on) = true;
	zend_hash_init(&PSG(devbufs), 8, NULL, NULL, 0);
	PSG(devbufs_on) = true;
	PSG(devcopies) = 0;
	return SUCCESS;
}

PHP_RSHUTDOWN_FUNCTION(skein)
{
	ps_job_rshutdown();
	zval_ptr_dtor(&PSG(default_project));   /* (the default project's object; libskein's default stays) */
	ZVAL_UNDEF(&PSG(default_project));
	ps_eager_rshutdown();
	if (PSG(ctx)) sk_context_quiesce(PSG(ctx));   /* in-flight work is cancelled and waited for; cached plans (and the tensors they hold) go */
	ps_callbacks_rshutdown();
	ps_snapshots_rshutdown();
	return SUCCESS;
}

PHP_MINFO_FUNCTION(skein)
{
	php_info_print_table_start();
	php_info_print_table_row(2, "skein support", "enabled");
	php_info_print_table_row(2, "extension version", PHP_SKEIN_VERSION);
	php_info_print_table_row(2, "libskein version", sk_version());
	php_info_print_table_end();
	DISPLAY_INI_ENTRIES();
}

static const zend_module_dep skein_deps[] = {
	ZEND_MOD_REQUIRED("buffers")
	ZEND_MOD_REQUIRED("standard")
	ZEND_MOD_END
};

zend_module_entry skein_module_entry = {
	STANDARD_MODULE_HEADER_EX, NULL, skein_deps,
	"skein",
	ext_functions,
	PHP_MINIT(skein),
	PHP_MSHUTDOWN(skein),
	PHP_RINIT(skein),
	PHP_RSHUTDOWN(skein),
	PHP_MINFO(skein),
	PHP_SKEIN_VERSION,
	PHP_MODULE_GLOBALS(skein),
	PHP_GINIT(skein),
	PHP_GSHUTDOWN(skein),
	NULL,
	STANDARD_MODULE_PROPERTIES_EX
};

#ifdef COMPILE_DL_SKEIN
# ifdef ZTS
ZEND_TSRMLS_CACHE_DEFINE()
# endif
ZEND_GET_MODULE(skein)
#endif

/* ---- the C API for other extensions ---- */
#include "php_skein_api.h"

PHP_SKEIN_API int php_skein_api_version(void) { return PHP_SKEIN_API_VERSION; }
PHP_SKEIN_API sk_context *php_skein_context(void) { return ps_ctx(); }
PHP_SKEIN_API void php_skein_expr_to_zval(sk_expr *e, zval *rv) { ps_expr_to_zval(e, rv); }
PHP_SKEIN_API void php_skein_throw(void) { ps_throw(); }

PHP_SKEIN_API bool php_skein_expr_from_zval(zval *value, sk_expr **out)
{
	ps_operand o;

	ZVAL_DEREF(value);
	if (Z_TYPE_P(value) != IS_OBJECT) { zend_type_error("Expected a Buffers\\Tensor or a Skein\\Expression, %s given", zend_zval_type_name(value)); return false; }
	if (!ps_operand_from_zval(value, 0, &o)) {
		if (!EG(exception)) zend_type_error("Expected a Buffers\\Tensor or a Skein\\Expression, %s given", zend_zval_type_name(value));
		return false;
	}
	*out = o.e;
	return true;
}
