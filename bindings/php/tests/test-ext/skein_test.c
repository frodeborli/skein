// SPDX-License-Identifier: MIT OR Apache-2.0
/* skein_test: a tiny backend plugin (skein_plugin.h) and the PHP functions that look into it, in one shared object: loaded by PHP as an
 * extension and by libskein as a plugin (SKEIN_PLUGIN_PATH). It proves the registry (a Project's backend, the backends' priority, the device of
 * the inputs, supports()) and that bound inputs, parameters and options arrive. For every program output it returns a Float64 tensor of
 * shape [3]: the sum of the first elements of all inputs and params, the number of inputs and the number of params. Not for production. */
#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "php.h"
#include "zend_exceptions.h"
#include "ext/standard/info.h"
#include <ext/buffers/php_buffers_api.h>
#include <ext/skein/php_skein_api.h>
#include "skein_plugin.h"
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>

static zend_long compiles, runs, frees, last_ninputs, last_nparams, last_nsteps, last_params_seen, payloads_freed;
static zend_long ini_priority = -1;
static zend_bool ini_failing;   /* (round 99) skein_test.failing_device: the test backend lists a GPU, test-gpu:0 (kind GPU), and every run of
                                * a plan compiled for it fails (SK_E_DEVICE): a device that fails at run time */
static zend_bool ini_gpus;   /* skein_test.gpus: the test backend lists two GPUs too (the default project's choice by free memory) */
static bool supports_all = true;
static bool run_unsupported;   /* bgt_set_run_unsupported(): every run is handed back (SK_E_UNSUPPORTED), as a backend does for what it finds it cannot run */
static char last_label[128];
static bool has_label;
static const sk_host_api *host;

/* ---- the plugin ---- */

typedef struct { const sk_program *p; bool fails; int run_ms; } plan_t;   /* (run_ms: compiler 4, item ii: an asynchronous run of that many ms) */
/* (compiler 4, item ii) the asynchronous runs in flight, and the most at once: runs of one graph never overlap */
static atomic_long in_flight, max_in_flight, async_runs;

static sk_status t_compile(void *state, const sk_program *p, const char *const *options, size_t n, void **plan_out)
{
	compiles++;
	last_nsteps = p->nsteps;
	last_params_seen = p->params ? (zend_long)p->nparams : -1;   /* -1: the program did not offer the captured tensors */
	has_label = false;
	for (size_t i = 0; i < n; i++) {
		if (!strncmp(options[i], "label=", 6)) {   /* a JSON string */
			const char *v = options[i] + 6;
			size_t l = strlen(v);
			if (l >= 2 && v[0] == '"') { snprintf(last_label, sizeof last_label, "%.*s", (int)(l - 2), v + 1); has_label = true; }
		}
		if (!strncmp(options[i], "fail=", 5)) return host->fail(SK_E_BACKEND, "the test backend was asked to fail");
		if (!strncmp(options[i], "compile_ms=", 11)) usleep((useconds_t)atoi(options[i] + 11) * 1000);   /* (compiler 4, item ii: a slow compile) */
	}
	plan_t *pl = malloc(sizeof *pl);
	pl->p = p;
	pl->fails = false;
	pl->run_ms = 0;
	for (size_t i = 0; i < n; i++) if (!strncmp(options[i], "run_ms=", 7)) pl->run_ms = atoi(options[i] + 7);
	for (size_t i = 0; i < n && ini_failing; i++) if (!strcmp(options[i], "device=\"test-gpu:0\"")) pl->fails = true;
	*plan_out = pl;
	return SK_OK;
}

static void t_free(void *state, void *plan) { frees++; free(plan); }

static double first_element(const DLManagedTensorVersioned *t)
{
	double d = 0;

	if (!t || t->dl_tensor.dtype.code != kDLFloat || t->dl_tensor.dtype.bits != 64) return 0;
	memcpy(&d, (const char *)t->dl_tensor.data + t->dl_tensor.byte_offset, sizeof d);
	return d;
}

typedef struct { DLManagedTensorVersioned m; int64_t shape[1], strides[1]; double v[3]; } out_t;
static void out_deleter(DLManagedTensorVersioned *m) { free(m->manager_ctx); }

static sk_status t_run(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	const sk_program *p = ((plan_t *)plan)->p;
	double sum = 0;

	runs++;
	if (((plan_t *)plan)->fails) return host->fail(SK_E_DEVICE, "the test device test-gpu:0 failed (skein_test.failing_device)");
	if (run_unsupported) return host->fail(SK_E_UNSUPPORTED, "the test backend hands this run back");
	last_ninputs = p->ninputs;
	last_nparams = p->nparams;
	for (uint32_t i = 0; i < p->ninputs; i++) sum += first_element(inputs[i]);
	for (uint32_t i = 0; i < p->nparams; i++) sum += first_element(params[i]);
	for (uint32_t k = 0; k < p->noutputs; k++) {
		double v[3] = { sum, (double)p->ninputs, (double)p->nparams };

		if (outputs[k]) {   /* a destination: Float64 [3], contiguous, host memory */
			memcpy((char *)outputs[k]->dl_tensor.data + outputs[k]->dl_tensor.byte_offset, v, sizeof v);
			continue;
		}
		out_t *o = calloc(1, sizeof *o);
		memcpy(o->v, v, sizeof v);
		o->m.version.major = DLPACK_MAJOR_VERSION;
		o->m.manager_ctx = o;
		o->m.deleter = out_deleter;
		o->shape[0] = 3; o->strides[0] = 1;
		o->m.dl_tensor.data = o->v;
		o->m.dl_tensor.device.device_type = kDLCPU;
		o->m.dl_tensor.ndim = 1;
		o->m.dl_tensor.dtype.code = kDLFloat; o->m.dl_tensor.dtype.bits = 64; o->m.dl_tensor.dtype.lanes = 1;
		o->m.dl_tensor.shape = o->shape;
		o->m.dl_tensor.strides = o->strides;
		outputs[k] = &o->m;
	}
	return SK_OK;
}

/* (compiler 4, item ii) option run_ms: the run's results made at once, its completion run_ms later from a thread of its own (a device's run in
 * flight); in_flight counts the runs between the two */
typedef struct { sk_completion *done; int ms; } later_t;
static void *t_later(void *a)
{
	later_t *l = a;
	usleep((useconds_t)l->ms * 1000);
	atomic_fetch_sub(&in_flight, 1);
	host->complete(l->done, SK_OK, NULL);
	free(l);
	return NULL;
}
static sk_status t_run_async(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
                             DLManagedTensorVersioned **outputs, sk_completion *done)
{
	plan_t *pl = plan;
	if (pl->run_ms <= 0) return SK_E_UNSUPPORTED;
	sk_status st = t_run(state, plan, params, inputs, scalars, outputs);
	if (st != SK_OK) return st;
	atomic_fetch_add(&async_runs, 1);
	long now = atomic_fetch_add(&in_flight, 1) + 1;
	for (long m = atomic_load(&max_in_flight); now > m && !atomic_compare_exchange_weak(&max_in_flight, &m, now);) {}
	later_t *l = malloc(sizeof *l);
	l->done = done; l->ms = pl->run_ms;
	pthread_t th;
	pthread_create(&th, NULL, t_later, l);
	pthread_detach(th);
	return SK_OK;
}

/* (compiler 4, item ii) a synchronous run is in flight while it runs, as an asynchronous one until its completion */
static sk_status t_run_counted(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars,
                               DLManagedTensorVersioned **outputs)
{
	long now = atomic_fetch_add(&in_flight, 1) + 1;
	for (long m = atomic_load(&max_in_flight); now > m && !atomic_compare_exchange_weak(&max_in_flight, &m, now);) {}
	sk_status st = t_run(state, plan, params, inputs, scalars, outputs);
	atomic_fetch_sub(&in_flight, 1);
	return st;
}

static bool t_supports(void *state, const sk_program *p, char *why, size_t n) { return supports_all; }

/* claims: its own external nodes (bgt-model), and the named operations listed with bgt_set_claims() */
static char claimed[16][32];
static int nclaimed;
static bool t_claims(void *state, const sk_program *p, uint32_t step, char *why, size_t n)
{
	const sk_step *s = &p->steps[step];

	if (s->op == SKOP_EXTERNAL) return s->name && !strcmp(s->name, "bgt-model");
	for (int i = 0; i < nclaimed; i++) if (s->op_name && !strcmp(s->op_name, claimed[i])) return true;
	snprintf(why, n, "the test backend does not list %s", s->op_name ? s->op_name : "it");
	return false;
}

/* (kind unknown: a test device is never the default project's choice; free memory reported, as a GPU's would be: devices() shows it) */
static const sk_backend_device devices[] = {
	{ sizeof(sk_backend_device), "cpu", "host", kDLCPU, 0, 0, true, 0, SK_DEVICE_KIND_UNKNOWN, 0 },
	{ sizeof(sk_backend_device), "test:0", "test", kDLExtDev, 0, 0, false, 0, SK_DEVICE_KIND_UNKNOWN, 3u << 20 },
};
/* (skein_test.gpus=1: two GPUs, 1 GiB and 3 GiB free, on two cards: the default project takes test-gpu:1) */
static const sk_backend_device devices_gpus[] = {
	{ sizeof(sk_backend_device), "cpu", "host", kDLCPU, 0, 0, true, 0, SK_DEVICE_KIND_UNKNOWN, 0 },
	{ sizeof(sk_backend_device), "test:0", "test", kDLExtDev, 0, 0, false, 0, SK_DEVICE_KIND_UNKNOWN, 3u << 20 },
	{ sizeof(sk_backend_device), "test-gpu:0", "card-a", kDLExtDev, 1, 4ull << 30, false, 0, SK_DEVICE_KIND_GPU, 1ull << 30 },
	{ sizeof(sk_backend_device), "test-gpu:1", "card-b", kDLExtDev, 2, 4ull << 30, false, 0, SK_DEVICE_KIND_GPU, 3ull << 30 },
};
/* (skein_test.failing_device=1: test-gpu:0, a GPU whose runs fail) */
static const sk_backend_device devices_failing[] = {
	{ sizeof(sk_backend_device), "cpu", "host", kDLCPU, 0, 0, true, 0, SK_DEVICE_KIND_UNKNOWN, 0 },
	{ sizeof(sk_backend_device), "test:0", "test", kDLExtDev, 0, 0, false, 0, SK_DEVICE_KIND_UNKNOWN, 3u << 20 },
	{ sizeof(sk_backend_device), "test-gpu:0", "card-f", kDLExtDev, 3, 4ull << 30, false, 0, SK_DEVICE_KIND_GPU, 0 },
};
static sk_status t_devices(void *state, const sk_backend_device **out, size_t *count)
{
	if (ini_failing) { *out = devices_failing; *count = 3; return SK_OK; }
	if (ini_gpus) { *out = devices_gpus; *count = 4; } else { *out = devices; *count = 2; }
	return SK_OK;
}

PHP_SKEIN_API sk_status skein_plugin_init(const sk_host_api *h, sk_register_backend_fn reg)
{
	sk_backend b;
	sk_status st;

	host = h;
	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "test";
	b.priority = (int32_t)ini_priority;
	b.devices = t_devices;
	b.supports = t_supports;
	b.compile = t_compile;
	b.free_plan = t_free;
	b.run = t_run_counted;
	b.run_async = t_run_async;
	b.claims = t_claims;
	if ((st = reg(&b)) != SK_OK) return st;
	/* the same backend under another name, declaring that its plans hold the captured tensors */
	b.name = "testc";
	b.priority = (int32_t)ini_priority - 1;
	b.flags = SK_BACKEND_CONST_PARAMS;
	if ((st = reg(&b)) != SK_OK) return st;
	/* (compiler 4, item ii) and with static shapes: a plan per input shape, compiled at the first run of each */
	b.name = "test_static";
	b.priority = (int32_t)ini_priority - 2;
	b.flags = SK_BACKEND_STATIC_SHAPES;
	return reg(&b);
}

/* ---- PHP functions ---- */

/* (compiler 4, item ii) the runs in flight at once, at most, and the asynchronous runs made (option run_ms) */
PHP_FUNCTION(bgt_in_flight)
{
	ZEND_PARSE_PARAMETERS_NONE();
	array_init(return_value);
	add_assoc_long(return_value, "max", (zend_long)atomic_load(&max_in_flight));
	add_assoc_long(return_value, "async_runs", (zend_long)atomic_load(&async_runs));
}

PHP_FUNCTION(bgt_stats)
{
	ZEND_PARSE_PARAMETERS_NONE();
	array_init(return_value);
	add_assoc_long(return_value, "compiles", compiles);
	add_assoc_long(return_value, "runs", runs);
	add_assoc_long(return_value, "frees", frees);
	add_assoc_long(return_value, "ninputs", last_ninputs);
	add_assoc_long(return_value, "nparams", last_nparams);
	add_assoc_long(return_value, "nsteps", last_nsteps);
	add_assoc_long(return_value, "params_seen", last_params_seen);
	if (has_label) add_assoc_string(return_value, "label", last_label);
}

/* bgt_set_claims(array $names): the named operations the test backend claims */
PHP_FUNCTION(bgt_set_claims)
{
	HashTable *names;
	zval *z;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(names) ZEND_PARSE_PARAMETERS_END();
	nclaimed = 0;
	ZEND_HASH_FOREACH_VAL(names, z) {
		if (Z_TYPE_P(z) == IS_STRING && nclaimed < 16) snprintf(claimed[nclaimed++], sizeof claimed[0], "%s", Z_STRVAL_P(z));
	} ZEND_HASH_FOREACH_END();
}

PHP_FUNCTION(bgt_set_run_unsupported)
{
	bool v;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_BOOL(v) ZEND_PARSE_PARAMETERS_END();
	run_unsupported = v;
}

PHP_FUNCTION(bgt_set_supports)
{
	bool v;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_BOOL(v) ZEND_PARSE_PARAMETERS_END();
	supports_all = v;
}

/* ---- a device that PHP cannot touch ---- */

static zend_class_entry *ce_device;
static ZEND_NAMED_FUNCTION(device_get_name) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_STRING("test:0"); }
static ZEND_NAMED_FUNCTION(device_get_id) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(0); }
static ZEND_NAMED_FUNCTION(device_get_host) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_FALSE; }
static void free_data(void *p) { free(p); }

/* bgt_device_tensor(int $n): a Float64 tensor of n elements (all 1.0) in memory that is flagged as being on the device "test:0" */
PHP_FUNCTION(bgt_device_tensor)
{
	zend_long n;
	double *mem;
	zval dev;
	zend_object *buf, *view;
	int64_t shape[1];

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_LONG(n) ZEND_PARSE_PARAMETERS_END();
	mem = malloc((n ? n : 1) * sizeof(double));
	for (zend_long i = 0; i < n; i++) mem[i] = 1.0;
	object_init_ex(&dev, ce_device);
	buf = buffers_buffer_create_foreign(mem, (size_t)n * sizeof(double), true, Z_OBJ(dev), free_data, mem);
	zval_ptr_dtor(&dev);
	if (!buf) RETURN_THROWS();
	shape[0] = n;
	view = buffers_tensor_create(buf, BUFFERS_DT_FLOAT64, 1, shape, NULL, 0);
	OBJ_RELEASE(buf);
	if (!view) RETURN_THROWS();
	RETURN_OBJ(view);
}

/* bgt_dlpack_tensor(int $ndim): a host Float32 tensor of ndim axes (each 1 but the last, 2), imported through ext-buffers' buffers_dlpack_import() */
typedef struct { DLManagedTensorVersioned m; int64_t shape[64], strides[64]; float data[2]; } dl_tensor_t;
static void dl_tensor_free(DLManagedTensorVersioned *m) { free(m->manager_ctx); }
PHP_FUNCTION(bgt_dlpack_tensor)
{
	zend_long nd;
	zend_object *t;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_LONG(nd) ZEND_PARSE_PARAMETERS_END();
	if (nd < 1 || nd > 64) { zend_argument_value_error(1, "must be 1 to 64"); RETURN_THROWS(); }
	dl_tensor_t *c = calloc(1, sizeof *c);
	for (zend_long i = 0; i < nd; i++) { c->shape[i] = i == nd - 1 ? 2 : 1; c->strides[i] = i == nd - 1 ? 1 : 2; }
	c->data[0] = 1.0f; c->data[1] = 2.0f;
	c->m.version.major = DLPACK_MAJOR_VERSION;
	c->m.version.minor = DLPACK_MINOR_VERSION;
	c->m.manager_ctx = c;
	c->m.deleter = dl_tensor_free;
	c->m.dl_tensor.data = c->data;
	c->m.dl_tensor.device.device_type = kDLCPU;
	c->m.dl_tensor.ndim = (int32_t)nd;
	c->m.dl_tensor.dtype.code = kDLFloat; c->m.dl_tensor.dtype.bits = 32; c->m.dl_tensor.dtype.lanes = 1;
	c->m.dl_tensor.shape = c->shape;
	c->m.dl_tensor.strides = c->strides;
	if (!(t = buffers_dlpack_import(&c->m))) { free(c); RETURN_THROWS(); }
	RETURN_OBJ(t);
}

/* bgt_op_info(string $name): the schema of an operation (sk_op_describe), or null */
PHP_FUNCTION(bgt_op_info)
{
	zend_string *name;
	sk_op_id id;
	const sk_op_schema *s;
	zval ops, attrs;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_STR(name) ZEND_PARSE_PARAMETERS_END();
	if (sk_op_lookup(php_skein_context(), ZSTR_VAL(name), &id) != SK_OK || sk_op_describe(php_skein_context(), id, &s) != SK_OK) RETURN_NULL();
	array_init(return_value);
	add_assoc_string(return_value, "name", s->name);
	add_assoc_string(return_value, "kind", s->kind == SK_OP_PRIMITIVE ? "primitive" : s->kind == SK_OP_NAMED ? "named" : "pseudo");
	array_init(&ops);
	for (size_t i = 0; i < s->noperands; i++) add_next_index_string(&ops, s->operands[i].name);
	add_assoc_zval(return_value, "operands", &ops);
	array_init(&attrs);
	for (size_t i = 0; i < s->nattrs; i++) add_next_index_string(&attrs, s->attrs[i].name);
	add_assoc_zval(return_value, "attributes", &attrs);
	add_assoc_long(return_value, "outputs", (zend_long)s->noutputs);
	add_assoc_string(return_value, "onnx", s->onnx);
	add_assoc_string(return_value, "stablehlo", s->stablehlo);
}

/* bgt_promote(DType $a, DType $b): sk_dtype_promote(), the dtype or the error */
PHP_FUNCTION(bgt_promote)
{
	zend_object *a, *b;
	sk_dtype r;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_OBJ_OF_CLASS(a, buffers_get_class(BUFFERS_CE_DTYPE))
		Z_PARAM_OBJ_OF_CLASS(b, buffers_get_class(BUFFERS_CE_DTYPE))
	ZEND_PARSE_PARAMETERS_END();
	if (sk_dtype_promote((sk_dtype)buffers_dtype_from_object(a), (sk_dtype)buffers_dtype_from_object(b), &r) != SK_OK) RETURN_STRING(sk_last_error()->message);
	buffers_dtype_to_zval(r, return_value);
}

static void payload_free(void *p) { free(p); payloads_freed++; }

static bool operands_of(HashTable *ops, sk_operand *vals, uint32_t *n, uint32_t max, const char *name)
{
	zval *z;

	*n = 0;
	ZEND_HASH_FOREACH_VAL(ops, z) {
		sk_expr *e;
		if (*n == max) break;
		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_OBJECT) { zend_type_error("An operand of '%s' must be a Tensor or an Expression", name); goto fail; }
		if (!php_skein_expr_from_zval(z, &e)) goto fail;
		vals[*n].kind = SK_OPERAND_EXPR;
		vals[*n].u.expr = e;
		(*n)++;
	} ZEND_HASH_FOREACH_END();
	return true;
fail:
	for (uint32_t i = 0; i < *n; i++) sk_expr_release(vals[i].u.expr);
	return false;
}

/* bgt_external(array $operands, int $outputs = 1): an opaque external node of the test backend, outputs Float64 [3] */
PHP_FUNCTION(bgt_external)
{
	HashTable *ops;
	zend_long nout = 1;
	sk_operand vals[8];
	uint32_t n;
	sk_dtype dts[4] = { SK_FLOAT64, SK_FLOAT64, SK_FLOAT64, SK_FLOAT64 };
	int32_t nds[4] = { 1, 1, 1, 1 };
	int64_t three[1] = { 3 };
	const int64_t *dims[4] = { three, three, three, three };
	sk_external_def def;
	sk_expr *out[4];
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ARRAY_HT(ops) Z_PARAM_OPTIONAL Z_PARAM_LONG(nout) ZEND_PARSE_PARAMETERS_END();
	if (nout < 1 || nout > 4) { zend_argument_value_error(2, "must be 1 to 4"); RETURN_THROWS(); }
	if (!operands_of(ops, vals, &n, 8, "bgt-model")) RETURN_THROWS();
	memset(&def, 0, sizeof def);
	def.struct_size = sizeof def;
	def.name = "bgt-model";
	def.key = "bgt-model-key";
	def.noutputs = (size_t)nout;
	def.output_dtypes = dts;
	def.output_ndims = nds;
	def.output_dims = dims;
	def.user_data = malloc(1);
	def.free_user_data = payload_free;
	st = sk_external(php_skein_context(), &def, vals, n, out, (size_t)nout);
	for (uint32_t i = 0; i < n; i++) sk_expr_release(vals[i].u.expr);
	if (st != SK_OK) { free(def.user_data); php_skein_throw(); RETURN_THROWS(); }
	array_init(return_value);
	for (zend_long k = 0; k < nout; k++) {
		zval z;
		php_skein_expr_to_zval(out[k], &z);
		sk_expr_release(out[k]);
		add_next_index_zval(return_value, &z);
	}
}

PHP_FUNCTION(bgt_payloads_freed) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_LONG(payloads_freed); }

ZEND_BEGIN_ARG_INFO_EX(ai_none, 0, 0, 0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_INFO_EX(ai_one, 0, 0, 1)
	ZEND_ARG_INFO(0, a0)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_INFO_EX(ai_one_two, 0, 0, 1)
	ZEND_ARG_INFO(0, a0)
	ZEND_ARG_INFO(0, a1)
ZEND_END_ARG_INFO()
ZEND_BEGIN_ARG_INFO_EX(ai_two, 0, 0, 2)
	ZEND_ARG_INFO(0, a0)
	ZEND_ARG_INFO(0, a1)
ZEND_END_ARG_INFO()

static const zend_function_entry functions[] = {
	PHP_FE(bgt_stats, ai_none)
	PHP_FE(bgt_in_flight, ai_none)
	PHP_FE(bgt_set_supports, ai_one)
	PHP_FE(bgt_set_run_unsupported, ai_one)
	PHP_FE(bgt_device_tensor, ai_one)
	PHP_FE(bgt_dlpack_tensor, ai_one)
	PHP_FE(bgt_op_info, ai_one)
	PHP_FE(bgt_promote, ai_two)
	PHP_FE(bgt_external, ai_one_two)
	PHP_FE(bgt_set_claims, ai_one)
	PHP_FE(bgt_payloads_freed, ai_none)
	PHP_FE_END
};

PHP_INI_BEGIN()
	PHP_INI_ENTRY("skein_test.priority", "-1", PHP_INI_SYSTEM, NULL)
	PHP_INI_ENTRY("skein_test.gpus", "0", PHP_INI_SYSTEM, NULL)
	PHP_INI_ENTRY("skein_test.failing_device", "0", PHP_INI_SYSTEM, NULL)
PHP_INI_END()

static PHP_MINIT_FUNCTION(skein_test)
{
	zend_class_entry ce;

	if (php_skein_api_version() != PHP_SKEIN_API_VERSION) {
		zend_error(E_CORE_ERROR, "skein_test was built for php-skein API %d, found %d", PHP_SKEIN_API_VERSION, php_skein_api_version());
		return FAILURE;
	}
	INIT_CLASS_ENTRY(ce, "BgtDevice", NULL);
	ce_device = zend_register_internal_class_ex(&ce, NULL);
	ce_device->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	buffers_implement_device(ce_device, device_get_name, device_get_id, device_get_host);
	buffers_register_device_type(ce_device, kDLExtDev);
	REGISTER_INI_ENTRIES();
	ini_priority = INI_INT("skein_test.priority");
	ini_gpus = INI_INT("skein_test.gpus") != 0;
	ini_failing = INI_INT("skein_test.failing_device") != 0;
	return SUCCESS;
}

static PHP_RSHUTDOWN_FUNCTION(skein_test)
{
	compiles = runs = frees = last_ninputs = last_nparams = last_nsteps = 0;
	has_label = false;
	supports_all = true;
	payloads_freed = 0;
	return SUCCESS;
}

static PHP_MSHUTDOWN_FUNCTION(skein_test)
{
	UNREGISTER_INI_ENTRIES();
	return SUCCESS;
}

static PHP_MINFO_FUNCTION(skein_test)
{
	php_info_print_table_start();
	php_info_print_table_row(2, "skein_test", "enabled");
	php_info_print_table_end();
}

static const zend_module_dep deps[] = {
	ZEND_MOD_REQUIRED("buffers")
	ZEND_MOD_REQUIRED("skein")
	ZEND_MOD_END
};

zend_module_entry skein_test_module_entry = {
	STANDARD_MODULE_HEADER_EX, NULL, deps,
	"skein_test", functions, PHP_MINIT(skein_test), PHP_MSHUTDOWN(skein_test), NULL, PHP_RSHUTDOWN(skein_test), PHP_MINFO(skein_test),
	"0.1.0-beta1", STANDARD_MODULE_PROPERTIES
};

ZEND_GET_MODULE(skein_test)
