/* Skein\onnx\: the ONNX importer (importer.php, run in PHP over the parser of parse.c), save() and the state of the onnxruntime plugin (through its
 * own API, skein_onnxruntime.h), ONNX operators as external nodes, and Skein\onnx\CudaDevice (a Buffers\Device for CUDA memory of that backend).
 * Ported from ext-buffers-onnx (model.c, node.c, cuda.c, buffers_onnx.c); the backend itself is the plugin now. */
#include "../php_skein.h"
#include "onnx.h"
#include "skein_onnxruntime.h"
#include "zend_exceptions.h"
#include "zend_smart_str.h"
#include "ext/json/php_json.h"
#include "ext/spl/spl_exceptions.h"
#include "SAPI.h"
#include "onnx_arginfo.h"
#include "importer_php.h"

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

/* Skein\onnx\load() as an importer: the file becomes Expressions (importer.php) */
static void import_model(zend_string *path, HashTable *providers, HashTable *options, zval *return_value)
{
	zval fname, params[3], ret;

	if (!zend_hash_str_exists(CG(class_table), ZEND_STRL("skein\\onnx\\importer"))) {
		if (zend_eval_stringl(importer_src, sizeof importer_src - 1, NULL, "skein onnx importer") == FAILURE || EG(exception)) {
			if (!EG(exception)) zend_throw_error(NULL, "The ONNX importer could not be compiled");
			return;
		}
	}
	ZVAL_STR_COPY(&params[0], path);
	if (providers) { ZVAL_ARR(&params[1], zend_array_dup(providers)); } else { array_init(&params[1]); add_next_index_string(&params[1], "cpu"); }
	if (options) { ZVAL_ARR(&params[2], zend_array_dup(options)); } else array_init(&params[2]);
	ZVAL_STRING(&fname, "Skein\\onnx\\Importer::load");
	if (call_user_function(NULL, NULL, &fname, &ret, 3, params) == SUCCESS && !EG(exception)) ZVAL_COPY_VALUE(return_value, &ret);
	zval_ptr_dtor(&fname);
	for (int i = 0; i < 3; i++) zval_ptr_dtor(&params[i]);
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
	skein_onnxruntime_save_fn save;
	sk_graph *g;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJECT_OF_CLASS(graph, ps_ce_graph)
		Z_PARAM_PATH_STR(path)
	ZEND_PARSE_PARAMETERS_END();
	if (!(g = ps_graph_handle(Z_OBJ_P(graph)))) { zend_throw_error(NULL, "This Graph was not constructed"); RETURN_THROWS(); }
	if (!(save = (skein_onnxruntime_save_fn)plugin_fn("skein_onnxruntime_save", true))) RETURN_THROWS();
	if (save(g, ZSTR_VAL(path)) != SK_OK) { ps_throw(); RETURN_THROWS(); }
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

/* ---- ONNX operators as external nodes ---- */

typedef struct {
	char *decomposer;     /* the PHP callable (a static method name) that builds the decomposition */
	uint8_t *raw; size_t rawlen;
	char *op;
	int64_t opset;
	uint32_t nin, nout;
	bool *present;
} node_data;

static void node_free(void *p)
{
	node_data *n = p;

	free(n->decomposer); free(n->raw); free(n->op); free(n->present);
	free(n);
}

static sk_status node_decompose(void *user_data, sk_context *ctx, const sk_expr *const *operands, size_t n, const sk_attr *attrs, size_t nattrs, sk_expr **outputs, size_t noutputs)
{
	node_data *nd = user_data;
	zval inputs, node, fname, ret, params[3], *at;
	uint32_t k = 0;
	sk_status res = SK_E_VALUE;

	(void)ctx; (void)n; (void)attrs; (void)nattrs;
	if (!bo_parse_node_public(nd->raw, nd->rawlen, &node)) return SK_E_VALUE;
	at = zend_hash_str_find(Z_ARRVAL(node), "attrs", 5);
	array_init(&inputs);
	for (uint32_t i = 0; i < nd->nin; i++) {
		zval z;

		if (nd->present[i]) ps_expr_to_zval((sk_expr *)operands[k++], &z); else ZVAL_NULL(&z);
		add_next_index_zval(&inputs, &z);
	}
	ZVAL_COPY_VALUE(&params[0], &inputs);
	ZVAL_COPY_VALUE(&params[1], at);
	ZVAL_LONG(&params[2], nd->opset);
	ZVAL_STRING(&fname, nd->decomposer);
	if (call_user_function(NULL, NULL, &fname, &ret, 3, params) == SUCCESS && !EG(exception)) {
		if (Z_TYPE(ret) == IS_ARRAY) {
			zval *z;
			uint32_t o = 0;

			res = SK_OK;
			ZEND_HASH_FOREACH_VAL(Z_ARRVAL(ret), z) {
				ps_operand op;

				if (o >= noutputs) break;
				ZVAL_DEREF(z);
				if (Z_TYPE_P(z) == IS_OBJECT) {
					if (!ps_operand_from_zval(z, 0, &op)) { res = SK_E_VALUE; break; }
					outputs[o] = op.e;
				}
				o++;
			} ZEND_HASH_FOREACH_END();
		} else zend_throw_error(NULL, "The decomposition of '%s' must return a list of outputs", nd->op);
		zval_ptr_dtor(&ret);
	}
	zval_ptr_dtor(&fname);
	zval_ptr_dtor(&inputs);
	zval_ptr_dtor(&node);
	return res;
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

/* Skein\onnx\_external(string $raw, string $op, string $domain, int $opset, array $present, array $operands, array $outputs, ?string $decomposer = null): array
 * $present: bool per input slot of the node; $operands: the Tensors/Expressions of the slots that are present; $outputs: [DType, ?shape] per output slot, null for an unused one */
ZEND_FUNCTION(Skein_onnx__external)
{
	zend_string *raw, *op, *domain, *decomposer = NULL;
	zend_long opset;
	HashTable *present, *operands, *outputs;
	node_data *nd;
	sk_external_def def;
	sk_attr at[6];
	int64_t *pres;
	sk_dtype *dts;
	int32_t *nds;
	int64_t (*dims)[BUFFERS_MAX_NDIM];
	const int64_t **dimp;
	ps_operand *ops;
	sk_value *vals;
	sk_expr **outs;
	uint32_t i, nops = 0, nout;
	smart_str key = {0};
	const char *backends[1] = { "onnxruntime" };
	zval *z;

	ZEND_PARSE_PARAMETERS_START(7, 8)
		Z_PARAM_STR(raw)
		Z_PARAM_STR(op)
		Z_PARAM_STR(domain)
		Z_PARAM_LONG(opset)
		Z_PARAM_ARRAY_HT(present)
		Z_PARAM_ARRAY_HT(operands)
		Z_PARAM_ARRAY_HT(outputs)
		Z_PARAM_OPTIONAL
		Z_PARAM_STR_OR_NULL(decomposer)
	ZEND_PARSE_PARAMETERS_END();
	nd = calloc(1, sizeof *nd);
	nd->raw = malloc(ZSTR_LEN(raw) ? ZSTR_LEN(raw) : 1);
	memcpy(nd->raw, ZSTR_VAL(raw), ZSTR_LEN(raw));
	nd->rawlen = ZSTR_LEN(raw);
	nd->op = strdup(ZSTR_VAL(op));
	nd->opset = opset;
	nd->nin = zend_hash_num_elements(present);
	nd->present = calloc(nd->nin ? nd->nin : 1, sizeof(bool));
	nd->nout = nout = zend_hash_num_elements(outputs);
	if (decomposer) nd->decomposer = strdup(ZSTR_VAL(decomposer));
	pres = ecalloc(nd->nin ? nd->nin : 1, sizeof *pres);
	i = 0;
	ZEND_HASH_FOREACH_VAL(present, z) { nd->present[i] = zend_is_true(z); pres[i] = nd->present[i]; i++; } ZEND_HASH_FOREACH_END();
	dts = ecalloc(nout ? nout : 1, sizeof *dts);
	nds = ecalloc(nout ? nout : 1, sizeof *nds);
	dims = ecalloc(nout ? nout : 1, sizeof *dims);
	dimp = ecalloc(nout ? nout : 1, sizeof *dimp);
	i = 0;
	ZEND_HASH_FOREACH_VAL(outputs, z) {
		dts[i] = SK_DTYPE_UNKNOWN; nds[i] = -1; dimp[i] = dims[i];
		if (Z_TYPE_P(z) == IS_ARRAY) {
			zval *dt = zend_hash_index_find(Z_ARRVAL_P(z), 0), *sh = zend_hash_index_find(Z_ARRVAL_P(z), 1), *d;

			if (dt && Z_TYPE_P(dt) == IS_OBJECT) dts[i] = (sk_dtype)buffers_dtype_from_object(Z_OBJ_P(dt));
			if (sh && Z_TYPE_P(sh) == IS_ARRAY && zend_hash_num_elements(Z_ARRVAL_P(sh)) <= BUFFERS_MAX_NDIM) {
				nds[i] = 0;
				ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(sh), d) { dims[i][nds[i]++] = Z_TYPE_P(d) == IS_LONG ? Z_LVAL_P(d) : -1; } ZEND_HASH_FOREACH_END();
			}
		}
		i++;
	} ZEND_HASH_FOREACH_END();
	/* the key: everything that decides what the node does (the attributes carry the bytes too) */
	smart_str_appends(&key, "onnx-node:");
	smart_str_appendl(&key, ZSTR_VAL(op), ZSTR_LEN(op));
	smart_str_appendc(&key, ':');
	smart_str_append_long(&key, opset);
	smart_str_0(&key);
	memset(at, 0, sizeof at);
	at[0].name = "onnx_op"; at[0].kind = SK_ATTR_STRING; at[0].u.s = ZSTR_VAL(op);
	at[1].name = "onnx_domain"; at[1].kind = SK_ATTR_STRING; at[1].u.s = ZSTR_VAL(domain);
	at[2].name = "onnx_opset"; at[2].kind = SK_ATTR_INT; at[2].u.i = opset;
	at[3].name = "onnx_present"; at[3].kind = SK_ATTR_INTS; at[3].u.ints.data = pres; at[3].u.ints.count = nd->nin;
	at[4].name = "onnx_noutputs"; at[4].kind = SK_ATTR_INT; at[4].u.i = nout;
	at[5].name = "onnx_node"; at[5].kind = SK_ATTR_BYTES; at[5].u.bytes.data = ZSTR_VAL(raw); at[5].u.bytes.size = ZSTR_LEN(raw);
	ops = ecalloc(zend_hash_num_elements(operands) + 1, sizeof *ops);
	vals = ecalloc(zend_hash_num_elements(operands) + 1, sizeof *vals);
	outs = ecalloc(nout ? nout : 1, sizeof *outs);
	ZEND_HASH_FOREACH_VAL(operands, z) {
		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_OBJECT || !ps_operand_from_zval(z, 0, &ops[nops])) {
			if (!EG(exception)) zend_type_error("An operand of '%s' must be a Tensor or an Expression", ZSTR_VAL(op));
			goto fail;
		}
		vals[nops] = ps_operand_value(&ops[nops]);
		nops++;
	} ZEND_HASH_FOREACH_END();
	memset(&def, 0, sizeof def);
	def.struct_size = sizeof def;
	def.name = nd->op;
	def.key = ZSTR_VAL(key.s);
	def.attrs = at;
	def.nattrs = 6;
	def.backends = backends;
	def.nbackends = 1;
	def.noutputs = nout;
	def.output_dtypes = dts;
	def.output_ndims = nds;
	def.output_dims = dimp;
	def.decompose = nd->decomposer ? node_decompose : NULL;
	def.user_data = nd;
	def.free_user_data = node_free;
	if (sk_external(ps_ctx(), &def, vals, nops, outs, nout) != SK_OK) { ps_throw(); goto fail; }
	nd = NULL;
	array_init(return_value);
	for (i = 0; i < nout; i++) {
		zval o;
		ps_expr_to_zval(outs[i], &o);
		sk_expr_release(outs[i]);
		add_next_index_zval(return_value, &o);
	}
fail:
	if (nd) node_free(nd);
	for (i = 0; i < nops; i++) ps_operand_release(&ops[i]);
	efree(ops); efree(vals); efree(outs); efree(pres); efree(dts); efree(nds); efree(dims); efree(dimp);
	smart_str_free(&key);
}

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
