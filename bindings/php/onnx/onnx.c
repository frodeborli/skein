/* Skein\onnx\: load() over libskein's ONNX importer (sk_onnx_load), save() and the state of the onnxruntime plugin (through its own API,
 * skein_onnxruntime.h), and Skein\onnx\CudaDevice (a Buffers\Device for CUDA memory of that backend). Ported from ext-buffers-onnx
 * (model.c, node.c, cuda.c, buffers_onnx.c); the backend itself is the plugin now. */
#include "../php_skein.h"
#include "onnx.h"
#include "skein_onnxruntime.h"
#include "zend_exceptions.h"
#include "zend_smart_str.h"
#include "ext/json/php_json.h"
#include "ext/spl/spl_exceptions.h"
#include "SAPI.h"
#include "onnx_arginfo.h"

static zend_class_entry *ce_cuda;
static zend_object_handlers cuda_handlers;
typedef struct { int id; zend_object std; } cuda_dev;
static cuda_dev *cuda_from(zend_object *o) { return (cuda_dev *)((char *)o - XtOffsetOf(cuda_dev, std)); }

int bo_dtype_from_onnx(int t)
{
	switch (t) {
	case 1: return BUFFERS_DT_FLOAT32; case 2: return BUFFERS_DT_UINT8; case 3: return BUFFERS_DT_INT8; case 4: return BUFFERS_DT_UINT16; case 5: return BUFFERS_DT_INT16;
	case 6: return BUFFERS_DT_INT32; case 7: return BUFFERS_DT_INT64; case 9: return BUFFERS_DT_BOOL; case 10: return BUFFERS_DT_FLOAT16; case 11: return BUFFERS_DT_FLOAT64;
	case 12: return BUFFERS_DT_UINT32; case 13: return BUFFERS_DT_UINT64; case 16: return BUFFERS_DT_BFLOAT16;
	}
	return -1;
}

/* ---- the plugin's API ---- */

static void *plugin_fn(const char *name, bool throw)
{
	void *f = NULL;

	if (sk_plugin_symbol(ps_ctx(), "onnxruntime", name, &f) != SK_OK) {
		if (throw) zend_throw_exception(spl_ce_RuntimeException, "The onnxruntime plugin is not loaded (libskein-backend-onnxruntime.so: the INI setting skein.plugins or SKEIN_PLUGIN_PATH)", 0);
		return NULL;
	}
	return f;
}

static bool get_info(skein_onnxruntime_info *i)
{
	skein_onnxruntime_get_info_fn f = (skein_onnxruntime_get_info_fn)plugin_fn("skein_onnxruntime_get_info", false);

	memset(i, 0, sizeof *i);
	if (!f) { i->error = "The onnxruntime plugin is not loaded (libskein-backend-onnxruntime.so: the INI setting skein.plugins or SKEIN_PLUGIN_PATH)"; i->cuda_error = i->error; return false; }
	f(i);
	return true;
}

ZEND_FUNCTION(Skein_onnx_available)
{
	skein_onnxruntime_info i;

	ZEND_PARSE_PARAMETERS_NONE();
	get_info(&i);
	RETURN_BOOL(i.available);
}

ZEND_FUNCTION(Skein_onnx_info)
{
	skein_onnxruntime_info i;

	ZEND_PARSE_PARAMETERS_NONE();
	get_info(&i);
	array_init(return_value);
	if (i.available) {
		add_assoc_string(return_value, "library", i.library);
		add_assoc_string(return_value, "version", i.version);
		add_assoc_long(return_value, "api_version", i.api_version);
		add_assoc_long(return_value, "sessions", i.sessions);
	} else {
		add_assoc_string(return_value, "error", i.error ? i.error : "");
	}
	add_assoc_long(return_value, "header_api_version", i.header_api_version ? i.header_api_version : 31);
}

ZEND_FUNCTION(Skein_onnx_cuda_info)
{
	skein_onnxruntime_info i;

	ZEND_PARSE_PARAMETERS_NONE();
	get_info(&i);
	array_init(return_value);
	add_assoc_long(return_value, "devices", i.cuda_devices);
	if (!i.cuda_devices) add_assoc_string(return_value, "error", i.cuda_error && i.cuda_error[0] ? i.cuda_error : "CUDA is not available");
}

/* "key=<json>" options for the plugin from load()'s providers and options */
static bool encode(zval *v, smart_str *s)
{
	return php_json_encode(s, v, PHP_JSON_UNESCAPED_SLASHES | PHP_JSON_UNESCAPED_UNICODE | PHP_JSON_PRESERVE_ZERO_FRACTION) == SUCCESS;
}

/* Skein\onnx\load() as an importer: libskein's sk_onnx_load() turns the file into expressions. The providers and options other than the
 * importer's own (fold, kv_cache) pin the graph to the onnxruntime backend with them. */
static void import_model(zend_string *path, HashTable *providers, HashTable *options, zval *return_value)
{
	smart_str *opts;
	const char **optv;
	uint32_t n = 0, cap = (options ? zend_hash_num_elements(options) : 0) + 2;
	bool explicit_ = false;
	sk_backend_spec spec;
	sk_graph *g = NULL;
	zval *p, pv;

	if (providers) {
		ZEND_HASH_FOREACH_VAL(providers, p) {
			ZVAL_DEREF(p);
			if (Z_TYPE_P(p) != IS_STRING) { zend_value_error("Unknown provider '%s' (this version knows 'cpu' and 'cuda')", zend_zval_type_name(p)); return; }
			{
				const char *v = Z_STRVAL_P(p);
				bool ok = !strcasecmp(v, "cpu") || !strcasecmp(v, "cuda");

				if (!ok && !strncasecmp(v, "cuda:", 5) && v[5]) { ok = true; for (const char *q = v + 5; *q; q++) if (*q < '0' || *q > '9') ok = false; }
				if (!ok) { zend_value_error("Unknown provider '%s' (this version knows 'cpu' and 'cuda')", v); return; }
			}
		} ZEND_HASH_FOREACH_END();
		explicit_ = !(zend_hash_num_elements(providers) == 1 && (p = zend_hash_index_find(providers, 0)) && Z_TYPE_P(p) == IS_STRING && !strcmp(Z_STRVAL_P(p), "cpu"));
	}
	opts = ecalloc(cap, sizeof *opts);
	optv = ecalloc(cap, sizeof *optv);
	if (options) {
		zend_string *k;
		zval *v;

		ZEND_HASH_FOREACH_STR_KEY_VAL(options, k, v) {
			if (!k || zend_string_equals_literal(k, "import")) continue;
			if (!zend_string_equals_literal(k, "fold") && !zend_string_equals_literal(k, "kv_cache")) explicit_ = true;
			smart_str_append(&opts[n], k);
			smart_str_appendc(&opts[n], '=');
			if (zend_string_equals_literal(k, "fold")) smart_str_appends(&opts[n], zend_is_true(v) ? "true" : "false");
			else encode(v, &opts[n]);
			smart_str_0(&opts[n]);
			n++;
		} ZEND_HASH_FOREACH_END();
	}
	if (explicit_) {
		if (providers) ZVAL_ARR(&pv, providers); else { array_init(&pv); add_next_index_string(&pv, "cpu"); }
		smart_str_appends(&opts[n], "providers=");
		encode(&pv, &opts[n]);
		smart_str_0(&opts[n]);
		n++;
		if (!providers) zval_ptr_dtor(&pv);
	}
	for (uint32_t i = 0; i < n; i++) optv[i] = ZSTR_VAL(opts[i].s);
	memset(&spec, 0, sizeof spec);
	spec.struct_size = sizeof spec;
	spec.backend = explicit_ ? "onnxruntime" : NULL;
	spec.options = optv;
	spec.noptions = n;
	if (sk_onnx_load(ps_ctx(), ZSTR_VAL(path), &spec, &g) != SK_OK) ps_throw();
	for (uint32_t i = 0; i < n; i++) smart_str_free(&opts[i]);
	efree(opts); efree(optv);
	if (g) RETVAL_OBJ(ps_graph_wrap(g));
}

zend_object *ps_graph_wrap(sk_graph *g);   /* graph.c */
sk_graph *ps_graph_handle(zend_object *o);

ZEND_FUNCTION(Skein_onnx_load)
{
	zend_string *path;
	HashTable *providers = NULL, *options = NULL;
	skein_onnxruntime_load_opaque_fn load;
	smart_str *opts;
	const char **optv;
	uint32_t n = 0;
	sk_graph *g = NULL;
	zval pv;

	ZEND_PARSE_PARAMETERS_START(1, 3)
		Z_PARAM_PATH_STR(path)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT(providers)
		Z_PARAM_ARRAY_HT(options)
	ZEND_PARSE_PARAMETERS_END();
	{
		zval *imp = options ? zend_hash_str_find(options, ZEND_STRL("import")) : NULL;

		if (!imp || zend_is_true(imp)) { import_model(path, providers, options, return_value); return; }
	}
	if (!(load = (skein_onnxruntime_load_opaque_fn)plugin_fn("skein_onnxruntime_load_opaque", true))) RETURN_THROWS();
	opts = ecalloc((options ? zend_hash_num_elements(options) : 0) + 1, sizeof *opts);
	optv = ecalloc((options ? zend_hash_num_elements(options) : 0) + 1, sizeof *optv);
	if (providers) ZVAL_ARR(&pv, providers); else ZVAL_EMPTY_ARRAY(&pv);
	smart_str_appends(&opts[n], "providers=");
	encode(&pv, &opts[n]);
	smart_str_0(&opts[n]);
	n++;
	if (options) {
		zend_string *k;
		zval *v;

		ZEND_HASH_FOREACH_STR_KEY_VAL(options, k, v) {
			if (!k || zend_string_equals_literal(k, "import")) continue;
			smart_str_append(&opts[n], k);
			smart_str_appendc(&opts[n], '=');
			encode(v, &opts[n]);
			smart_str_0(&opts[n]);
			n++;
		} ZEND_HASH_FOREACH_END();
	}
	for (uint32_t i = 0; i < n; i++) optv[i] = ZSTR_VAL(opts[i].s);
	if (load(ps_ctx(), ZSTR_VAL(path), optv, n, &g) != SK_OK) ps_throw();
	for (uint32_t i = 0; i < n; i++) smart_str_free(&opts[i]);
	efree(opts); efree(optv);
	if (!g) RETURN_THROWS();
	RETURN_OBJ(ps_graph_wrap(g));
}

ZEND_FUNCTION(Skein_onnx_save)
{
	zval *graph;
	zend_string *path;
	sk_graph *g;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJECT_OF_CLASS(graph, ps_ce_graph)
		Z_PARAM_PATH_STR(path)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = ps_graph_handle(Z_OBJ_P(graph)))) { zend_throw_error(NULL, "This Graph was not constructed"); RETURN_THROWS(); }
	if (sk_onnx_save(g, ZSTR_VAL(path)) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

ZEND_FUNCTION(Skein_onnx_copy_into)
{
	zval *zd, *zs;
	ps_dl d, s;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJECT(zd)
		Z_PARAM_OBJECT(zs)
	ZEND_PARSE_PARAMETERS_END();
	if (!buffers_is_tensor(Z_OBJ_P(zd))) { zend_argument_type_error(1, "must be a Tensor"); RETURN_THROWS(); }
	if (!buffers_is_tensor(Z_OBJ_P(zs))) { zend_argument_type_error(2, "must be a Tensor"); RETURN_THROWS(); }
	if (!ps_tensor_dlpack(Z_OBJ_P(zd), &d) || !ps_tensor_dlpack(Z_OBJ_P(zs), &s)) RETURN_THROWS();
	if (sk_copy(ps_ctx(), &d.m, &s.m) != SK_OK) { ps_throw(); RETURN_THROWS(); }
}

/* Skein\onnx\_freeze(): the same memory as a read-only tensor (a folded constant: the plans bake read-only captured tensors into the session) */
ZEND_FUNCTION(Skein_onnx__freeze)
{
	zval *zt;
	buffers_tensor_info ti;
	buffers_buffer_info bi;
	zend_object *nb, *nt;

	ZEND_PARSE_PARAMETERS_START(1, 1)
		Z_PARAM_OBJECT(zt)
	ZEND_PARSE_PARAMETERS_END();
	if (!buffers_is_tensor(Z_OBJ_P(zt)) || buffers_tensor_get_info(Z_OBJ_P(zt), &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) {
		if (!EG(exception)) zend_argument_type_error(1, "must be a Tensor");
		return;
	}
	if (!ti.writable || !bi.host_accessible) { RETURN_COPY(zt); }
	nb = buffers_buffer_create_owned(bi.base, bi.length, false, NULL, ti.buffer);
	if (!nb) return;
	nt = buffers_tensor_create(nb, ti.dtype, ti.ndim, ti.shape, ti.strides, ti.byte_offset);
	OBJ_RELEASE(nb);
	if (!nt) return;
	RETURN_OBJ(nt);
}

/* Expression::$attributes of an ONNX node: its operator's attributes, parsed from the NodeProto */
static void describe_node(const sk_attr *a, zval *attrs)
{
	zval node, *at;

	if (strcmp(a->name, "onnx_node")) return;
	if (bo_parse_node_public(a->u.bytes.data, a->u.bytes.size, &node)) {
		at = zend_hash_str_find(Z_ARRVAL(node), "attrs", 5);
		if (at) { Z_TRY_ADDREF_P(at); add_assoc_zval(attrs, "onnx_attributes", at); }
		zval_ptr_dtor(&node);
	} else zend_clear_exception();
}
extern void (*ps_describe_bytes)(const sk_attr *a, zval *attrs);

/* ---- Skein\onnx\CudaDevice ---- */

static zend_object *cuda_create(zend_class_entry *ce)
{
	cuda_dev *d = zend_object_alloc(sizeof(cuda_dev), ce);

	zend_object_std_init(&d->std, ce);
	d->std.handlers = &cuda_handlers;
	return &d->std;
}

static zend_object *cuda_object(int id)
{
	zend_object *o = cuda_create(ce_cuda);
	cuda_from(o)->id = id;
	return o;
}

ZEND_METHOD(Skein_onnx_CudaDevice, __construct)
{
	zend_long id = 0;
	skein_onnxruntime_info i;

	ZEND_PARSE_PARAMETERS_START(0, 1)
		Z_PARAM_OPTIONAL
		Z_PARAM_LONG(id)
	ZEND_PARSE_PARAMETERS_END();
	get_info(&i);
	if (!i.cuda_devices) { zend_throw_exception(spl_ce_RuntimeException, i.cuda_error && i.cuda_error[0] ? i.cuda_error : "CUDA is not available", 0); RETURN_THROWS(); }
	if (id < 0 || id >= i.cuda_devices || id >= 16) { zend_argument_value_error(1, "must be a device between 0 and %d", i.cuda_devices - 1); RETURN_THROWS(); }
	cuda_from(Z_OBJ_P(ZEND_THIS))->id = (int)id;
}

static ZEND_NAMED_FUNCTION(dev_get_name) { char b[24]; ZEND_PARSE_PARAMETERS_NONE(); snprintf(b, sizeof b, "cuda:%d", cuda_from(Z_OBJ_P(ZEND_THIS))->id); RETURN_STRING(b); }
static ZEND_NAMED_FUNCTION(dev_get_id) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(cuda_from(Z_OBJ_P(ZEND_THIS))->id); }
static ZEND_NAMED_FUNCTION(dev_get_host) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_FALSE; }

/* Tensor::to(): libskein moves it (the onnxruntime plugin copies between host and CUDA memory with the layout of the tensor kept) */
static zend_object *cuda_transfer(zend_object *view, zend_object *device)
{
	ps_dl src;
	DLManagedTensorVersioned *out = NULL;
	char name[24];
	bool upload = instanceof_function(device->ce, ce_cuda);

	if (!upload && device != buffers_cpu_device()) { zend_throw_error(NULL, "CUDA transfers go to a CudaDevice or to the CPU"); return NULL; }
	if (!ps_tensor_dlpack(view, &src)) return NULL;
	if (upload) snprintf(name, sizeof name, "cuda:%d", cuda_from(device)->id); else snprintf(name, sizeof name, "cpu");
	if (!upload && src.m.dl_tensor.device.device_type != kDLCUDA) { zend_throw_error(NULL, "The tensor is not on a CudaDevice"); return NULL; }
	if (sk_transfer(ps_ctx(), &src.m, name, &out) != SK_OK) { ps_throw(); return NULL; }
	return ps_tensor_from_dlpack(out, "onnxruntime");
}

/* the Device object of a result on a CUDA device (tensor.c asks) */
static zend_object *device_for(const DLDevice *d)
{
	return d->device_type == kDLCUDA ? cuda_object(d->device_id) : NULL;
}
extern zend_object *(*ps_device_object)(const DLDevice *d);

void ps_onnx_minit(void)
{
	zend_class_entry ce;

	zend_register_functions(NULL, ext_functions, NULL, MODULE_PERSISTENT);
	INIT_CLASS_ENTRY(ce, "Skein\\onnx\\CudaDevice", class_Skein_onnx_CudaDevice_methods);
	ce_cuda = zend_register_internal_class_ex(&ce, NULL);
	ce_cuda->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ce_cuda->create_object = cuda_create;
	memcpy(&cuda_handlers, zend_get_std_object_handlers(), sizeof cuda_handlers);
	cuda_handlers.offset = XtOffsetOf(cuda_dev, std);
	cuda_handlers.clone_obj = NULL;
	buffers_implement_device(ce_cuda, dev_get_name, dev_get_id, dev_get_host);
	buffers_register_device_type(ce_cuda, kDLCUDA);
	buffers_register_transfer(ce_cuda, cuda_transfer);
	ps_device_object = device_for;
	ps_describe_bytes = describe_node;
	/* the library and the threads of the plugin come from the environment: the INI settings set it before the plugin loads */
	{
		const char *lib = INI_STR("skein.onnxruntime_library"), *cudart = INI_STR("skein.cudart");
		zend_long threads = INI_INT("skein.onnxruntime_threads");

		if (lib && *lib) setenv("SKEIN_ONNXRUNTIME_LIBRARY", lib, 1);
		const char *pj = INI_STR("skein.pjrt_plugin");
		if (pj && *pj) setenv("SKEIN_PJRT_PLUGIN", pj, 1);   /* (the pjrt backend reads it when it first loads its plugin) */
		if (cudart && *cudart) setenv("SKEIN_CUDART", cudart, 1);
		if (threads >= 0) {
			char b[24];
			snprintf(b, sizeof b, ZEND_LONG_FMT, threads);
			setenv("SKEIN_ONNXRUNTIME_THREADS", b, 1);
		} else if (strcmp(sapi_module.name, "cli") && strcmp(sapi_module.name, "cli-server") && !getenv("SKEIN_ONNXRUNTIME_THREADS")) {
			setenv("SKEIN_ONNXRUNTIME_THREADS", "1", 1);   /* one thread per request in a web SAPI (the CLI: the cores of the NUMA node) */
		}
	}
}

void ps_onnx_mshutdown(void)
{
	zend_unregister_functions(ext_functions, -1, NULL);
}
