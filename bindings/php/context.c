/* Skein\Context: the settings of graphs and runs as one immutable value (with*() return copies). No ambient or scoped state: an object carries its
 * context (Graph::withContext()), a run may pass one (compute(..., context: $c)), and Context::setDefault() sets the process-wide default that the
 * others fall back to. Resolution: a product's own precision > the run's context > the graph's > the default > what the priority implies. The policy
 * keys (priority, matmul_precision, deterministic, fused_kernels, require_kernels) are libskein's (sk_graph_with_policy, the context's options);
 * backend, options, devices and placement select where a graph runs (sk_graph_with_backend); waiter is the async waiter of its runs. */
#include "php_skein.h"
#include "ext/standard/php_var.h"
#include "zend_smart_str.h"
#include "skein_arginfo.h"

zend_class_entry *ps_ce_context;
static zend_object_handlers context_handlers;

typedef struct {
	HashTable s;      /* the settings that are set: key => value */
	zend_object std;
} ps_context;

static ps_context *ctx_from(zend_object *o) { return (ps_context *)((char *)o - XtOffsetOf(ps_context, std)); }

static zend_object *context_create(zend_class_entry *ce)
{
	ps_context *c = zend_object_alloc(sizeof(ps_context), ce);
	zend_object_std_init(&c->std, ce);
	c->std.handlers = &context_handlers;
	zend_hash_init(&c->s, 8, NULL, ZVAL_PTR_DTOR, 0);
	return &c->std;
}

static void context_free(zend_object *o)
{
	zend_hash_destroy(&ctx_from(o)->s);
	zend_object_std_dtor(o);
}

/* the settings' values for the cycle collector, as a list: a HashTable returned from get_gc must be a refcounted array of its own (the collector
 * marks it), and s is part of the object (returning it corrupted memory when a Context was collected in a cycle: a resumed Trainer's optimizer) */
static HashTable *context_gc(zend_object *o, zval **table, int *n)
{
	zend_get_gc_buffer *buf = zend_get_gc_buffer_create();
	zval *v;
	ZEND_HASH_FOREACH_VAL(&ctx_from(o)->s, v) zend_get_gc_buffer_add_zval(buf, v); ZEND_HASH_FOREACH_END();
	zend_get_gc_buffer_use(buf, table, n);
	return zend_std_get_properties(o);
}

HashTable *ps_context_settings(zend_object *o) { return &ctx_from(o)->s; }

static const char *const KEYS[] = { "priority", "matmul_precision", "deterministic", "fused_kernels", "require_kernels", "backend", "options", "devices", "placement", "waiter",
	"batching", "max_batch", "max_batch_tokens" };   /* (the constructor's arguments: the first ten) */

/* validates and stores one setting (null: unset); false after a thrown error */
static bool set_one(HashTable *s, const char *key, zval *v)
{
	bool known = false;
	for (size_t i = 0; i < sizeof KEYS / sizeof *KEYS; i++) if (!strcmp(KEYS[i], key)) known = true;
	if (!known) { zend_value_error("Skein\\Context has no setting '%s' (priority, matmul_precision, deterministic, fused_kernels, require_kernels, backend, options, devices, placement, waiter, batching, max_batch, max_batch_tokens)", key); return false; }
	if (!v || Z_TYPE_P(v) == IS_NULL) { zend_hash_str_del(s, key, strlen(key)); return true; }
	if (!strcmp(key, "priority")) {
		sk_priority p;
		if (Z_TYPE_P(v) != IS_STRING || sk_priority_parse(Z_STRVAL_P(v), &p) != SK_OK) { zend_value_error("priority is 'fastest', 'balanced' or 'accurate'"); return false; }
	} else if (!strcmp(key, "matmul_precision")) {
		sk_precision p;
		if (Z_TYPE_P(v) != IS_STRING || sk_precision_parse(Z_STRVAL_P(v), &p) != SK_OK) { zend_value_error("matmul_precision is 'medium', 'high' or 'highest'"); return false; }
	} else if (!strcmp(key, "deterministic") || !strcmp(key, "fused_kernels") || !strcmp(key, "require_kernels")) {
		if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE) { zend_type_error("%s is a bool", key); return false; }
	} else if (!strcmp(key, "backend") || !strcmp(key, "placement")) {
		if (Z_TYPE_P(v) != IS_STRING) { zend_type_error("%s is a string", key); return false; }
	} else if (!strcmp(key, "options") || !strcmp(key, "devices")) {
		if (Z_TYPE_P(v) != IS_ARRAY) { zend_type_error("%s is an array", key); return false; }
	} else if (!strcmp(key, "waiter")) {
		if (!zend_is_callable(v, 0, NULL)) { zend_type_error("waiter is a callable"); return false; }
	} else if (!strcmp(key, "batching")) {
		if (Z_TYPE_P(v) != IS_STRING || (strcmp(Z_STRVAL_P(v), "dynamic") && strcmp(Z_STRVAL_P(v), "off"))) { zend_value_error("batching is 'dynamic' or 'off'"); return false; }
	} else if (!strcmp(key, "max_batch") || !strcmp(key, "max_batch_tokens")) {
		if (Z_TYPE_P(v) != IS_LONG || Z_LVAL_P(v) < 0) { zend_value_error("%s is a number of %s, 0 or more (0: %s)", key, key[9] ? "tokens" : "rows", key[9] ? "no cap" : "the default"); return false; }
	}
	Z_TRY_ADDREF_P(v);
	zend_hash_str_update(s, key, strlen(key), v);
	return true;
}

static zend_object *context_copy(zend_object *src)
{
	zend_object *o = context_create(ps_ce_context);
	if (src) zend_hash_copy(&ctx_from(o)->s, &ctx_from(src)->s, zval_add_ref);
	return o;
}

/* the policy keys of a context as "key=<json>" strings (ps_free_options) */
void ps_context_policy(HashTable *s, char ***out, size_t *n)
{
	static const char *const pk[] = { "priority", "matmul_precision", "deterministic", "fused_kernels", "require_kernels", "batching", "max_batch", "max_batch_tokens" };
	*out = NULL; *n = 0;
	for (size_t i = 0; i < sizeof pk / sizeof *pk; i++) {
		zval *v = zend_hash_str_find(s, pk[i], strlen(pk[i]));
		char buf[160];
		if (!v) continue;
		if (Z_TYPE_P(v) == IS_LONG) snprintf(buf, sizeof buf, "%s=" ZEND_LONG_FMT, pk[i], Z_LVAL_P(v));
		else if (Z_TYPE_P(v) == IS_STRING) snprintf(buf, sizeof buf, "%s=\"%s\"", pk[i], Z_STRVAL_P(v));
		else snprintf(buf, sizeof buf, "%s=%s", pk[i], Z_TYPE_P(v) == IS_TRUE ? "true" : "false");
		*out = erealloc(*out, sizeof(char *) * (*n + 1));
		(*out)[(*n)++] = estrdup(buf);
	}
}

/* the graph `g` under context settings `s`: its backend, options, devices and placement (when the context sets any of them), then its policy keys;
 * NULL after a thrown error */
sk_graph *ps_context_apply(sk_graph *g, HashTable *s)
{
	zval *be = zend_hash_str_find(s, "backend", 7), *opts = zend_hash_str_find(s, "options", 7), *devs = zend_hash_str_find(s, "devices", 7), *pl = zend_hash_str_find(s, "placement", 9);
	sk_graph *cur = g, *ng;
	char **kv; size_t nkv;

	sk_graph_retain(g);
	if (be || opts || devs || pl) {
		sk_backend_spec spec;
		char **o = NULL; size_t no = 0;
		const char **dv = NULL; size_t nd = 0;
		zval *d;
		if (!ps_encode_options(opts ? Z_ARRVAL_P(opts) : NULL, &o, &no)) { ps_free_options(o, no); sk_graph_release(cur); return NULL; }
		memset(&spec, 0, sizeof spec);
		spec.struct_size = sizeof spec;
		spec.backend = be ? Z_STRVAL_P(be) : "auto";
		spec.options = (const char *const *)o; spec.noptions = no;
		if (devs) {
			dv = ecalloc(zend_hash_num_elements(Z_ARRVAL_P(devs)) + 1, sizeof *dv);
			ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(devs), d) { if (Z_TYPE_P(d) == IS_STRING) dv[nd++] = Z_STRVAL_P(d); } ZEND_HASH_FOREACH_END();
			spec.devices = dv; spec.ndevices = nd;
		}
		if (pl) spec.placement = Z_STRVAL_P(pl);
		sk_status st = sk_graph_with_backend(cur, &spec, &ng);
		ps_free_options(o, no);
		if (dv) efree(dv);
		sk_graph_release(cur);
		if (st != SK_OK) { ps_throw(); return NULL; }
		cur = ng;
	}
	ps_context_policy(s, &kv, &nkv);
	if (nkv) {
		sk_status st = sk_graph_with_policy(cur, (const char *const *)kv, nkv, &ng);
		ps_free_options(kv, nkv);
		sk_graph_release(cur);
		if (st != SK_OK) { ps_throw(); return NULL; }
		cur = ng;
	}
	return cur;
}

/* a key that identifies the settings that make a graph (not the waiter) */
zend_string *ps_context_key(HashTable *s)
{
	smart_str k = {0};
	zval copy, *w;
	php_serialize_data_t vs;
	ZVAL_ARR(&copy, zend_array_dup(s));
	if ((w = zend_hash_str_find(Z_ARRVAL(copy), "waiter", 6))) zend_hash_str_del(Z_ARRVAL(copy), "waiter", 6);
	PHP_VAR_SERIALIZE_INIT(vs);
	php_var_serialize(&k, &copy, &vs);
	PHP_VAR_SERIALIZE_DESTROY(vs);
	zval_ptr_dtor(&copy);
	smart_str_0(&k);
	return k.s ? k.s : ZSTR_EMPTY_ALLOC();
}

/* ---- the default ---- */

static zval default_ctx;   /* (per process; reset at the end of a request) */

/* where a graph runs (backend, options, devices, placement) is set in s */
bool ps_context_has_spec(HashTable *s)
{
	return s && (zend_hash_str_exists(s, "backend", 7) || zend_hash_str_exists(s, "options", 7) || zend_hash_str_exists(s, "devices", 7) || zend_hash_str_exists(s, "placement", 9));
}

/* the default context's backend, options, devices and placement (a new array; NULL: none set): what a graph without a backend of its own runs on */
HashTable *ps_context_default_spec(void)
{
	if (Z_TYPE(default_ctx) != IS_OBJECT || !ps_context_has_spec(&ctx_from(Z_OBJ(default_ctx))->s)) return NULL;
	HashTable *r = zend_new_array(4);
	static const char *const k[] = { "backend", "options", "devices", "placement" };
	for (int i = 0; i < 4; i++) { zval *v = zend_hash_str_find(&ctx_from(Z_OBJ(default_ctx))->s, k[i], strlen(k[i])); if (v) { Z_TRY_ADDREF_P(v); zend_hash_str_update(r, k[i], strlen(k[i]), v); } }
	return r;
}

zend_object *ps_context_default(void) { return Z_TYPE(default_ctx) == IS_OBJECT ? Z_OBJ(default_ctx) : NULL; }

static void apply_default(HashTable *s)
{
	static const char *const pk[] = { "priority", "matmul_precision", "deterministic", "fused_kernels", "require_kernels", "batching", "max_batch", "max_batch_tokens" };
	char buf[200];
	for (size_t i = 0; i < sizeof pk / sizeof *pk; i++) {
		zval *v = s ? zend_hash_str_find(s, pk[i], strlen(pk[i])) : NULL;
		if (!v) snprintf(buf, sizeof buf, "%s=", pk[i]);
		else if (Z_TYPE_P(v) == IS_LONG) snprintf(buf, sizeof buf, "%s=" ZEND_LONG_FMT, pk[i], Z_LVAL_P(v));
		else if (Z_TYPE_P(v) == IS_STRING) snprintf(buf, sizeof buf, "%s=%s", pk[i], Z_STRVAL_P(v));
		else snprintf(buf, sizeof buf, "%s=%s", pk[i], Z_TYPE_P(v) == IS_TRUE ? "true" : "false");
		sk_context_set_option(ps_ctx(), buf);
	}
	zval *w = s ? zend_hash_str_find(s, "waiter", 6) : NULL;
	zval_ptr_dtor(&PSG(waiter));
	if (w) ZVAL_COPY(&PSG(waiter), w); else ZVAL_UNDEF(&PSG(waiter));
}

void ps_context_rshutdown(void)
{
	zval_ptr_dtor(&default_ctx);
	ZVAL_UNDEF(&default_ctx);
}

/* ---- methods ---- */

PHP_METHOD(Skein_Context, __construct)
{
	zval *a[10] = { 0 };
	ZEND_PARSE_PARAMETERS_START(0, 10)
		Z_PARAM_OPTIONAL
		Z_PARAM_ZVAL(a[0]) Z_PARAM_ZVAL(a[1]) Z_PARAM_ZVAL(a[2]) Z_PARAM_ZVAL(a[3]) Z_PARAM_ZVAL(a[4])
		Z_PARAM_ZVAL(a[5]) Z_PARAM_ZVAL(a[6]) Z_PARAM_ZVAL(a[7]) Z_PARAM_ZVAL(a[8]) Z_PARAM_ZVAL(a[9])
	ZEND_PARSE_PARAMETERS_END();
	HashTable *s = &ctx_from(Z_OBJ_P(ZEND_THIS))->s;
	for (int i = 0; i < 10; i++) {
		if (!a[i] || Z_TYPE_P(a[i]) == IS_NULL) continue;
		if (i == 6 && Z_TYPE_P(a[i]) == IS_ARRAY && !zend_hash_num_elements(Z_ARRVAL_P(a[i]))) continue;   /* (options: [] is none) */
		if (!set_one(s, KEYS[i], a[i])) RETURN_THROWS();
	}
}

static void with1(INTERNAL_FUNCTION_PARAMETERS, const char *key)
{
	zval *v;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ZVAL(v) ZEND_PARSE_PARAMETERS_END();
	zend_object *o = context_copy(Z_OBJ_P(ZEND_THIS));
	if (!set_one(&ctx_from(o)->s, key, v)) { OBJ_RELEASE(o); RETURN_THROWS(); }
	RETURN_OBJ(o);
}

PHP_METHOD(Skein_Context, withPriority) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "priority"); }
PHP_METHOD(Skein_Context, withMatmulPrecision) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "matmul_precision"); }
PHP_METHOD(Skein_Context, withDeterministic) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "deterministic"); }
PHP_METHOD(Skein_Context, withFusedKernels) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "fused_kernels"); }
PHP_METHOD(Skein_Context, withRequireKernels) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "require_kernels"); }
PHP_METHOD(Skein_Context, withWaiter) { with1(INTERNAL_FUNCTION_PARAM_PASSTHRU, "waiter"); }

/* dynamic batching: 'dynamic' or 'off', rows per coalesced run, tokens per coalesced run (null: unset) */
PHP_METHOD(Skein_Context, withBatching)
{
	zval *mode = NULL, *rows = NULL, *tokens = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 3) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(mode) Z_PARAM_ZVAL(rows) Z_PARAM_ZVAL(tokens) ZEND_PARSE_PARAMETERS_END();
	zend_object *o = context_copy(Z_OBJ_P(ZEND_THIS));
	if (!set_one(&ctx_from(o)->s, "batching", mode) || !set_one(&ctx_from(o)->s, "max_batch", rows) || !set_one(&ctx_from(o)->s, "max_batch_tokens", tokens)) { OBJ_RELEASE(o); RETURN_THROWS(); }
	RETURN_OBJ(o);
}

PHP_METHOD(Skein_Context, withBackend)
{
	zval *name, *opts = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(name) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(opts) ZEND_PARSE_PARAMETERS_END();
	zend_object *o = context_copy(Z_OBJ_P(ZEND_THIS));
	if (!set_one(&ctx_from(o)->s, "backend", name) || !set_one(&ctx_from(o)->s, "options", opts && Z_TYPE_P(opts) == IS_ARRAY && !zend_hash_num_elements(Z_ARRVAL_P(opts)) ? NULL : opts)) { OBJ_RELEASE(o); RETURN_THROWS(); }
	RETURN_OBJ(o);
}

PHP_METHOD(Skein_Context, withDevices)
{
	zval *devs, *pl = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_ZVAL(devs) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(pl) ZEND_PARSE_PARAMETERS_END();
	zend_object *o = context_copy(Z_OBJ_P(ZEND_THIS));
	if (!set_one(&ctx_from(o)->s, "devices", devs) || !set_one(&ctx_from(o)->s, "placement", pl)) { OBJ_RELEASE(o); RETURN_THROWS(); }
	RETURN_OBJ(o);
}

/* the settings that are set (a waiter is left out: not data) */
PHP_METHOD(Skein_Context, toArray)
{
	ZEND_PARSE_PARAMETERS_NONE();
	RETVAL_ARR(zend_array_dup(&ctx_from(Z_OBJ_P(ZEND_THIS))->s));
	zend_hash_str_del(Z_ARRVAL_P(return_value), "waiter", 6);
}

PHP_METHOD(Skein_Context, default)
{
	ZEND_PARSE_PARAMETERS_NONE();
	if (ps_context_default()) RETURN_OBJ_COPY(ps_context_default());
	RETURN_OBJ(context_create(ps_ce_context));
}

void ps_context_set_default(zend_object *c)
{
	zval_ptr_dtor(&default_ctx);
	if (c) ZVAL_OBJ_COPY(&default_ctx, c); else ZVAL_UNDEF(&default_ctx);
	apply_default(c ? &ctx_from(c)->s : NULL);
	zval *be = c ? zend_hash_str_find(&ctx_from(c)->s, "backend", 7) : NULL;   /* the default backend (graphs without one of their own) */
	char kv[160];
	snprintf(kv, sizeof kv, "default_backend=%s", be ? Z_STRVAL_P(be) : PSG(ini_backend) ? ZSTR_VAL(PSG(ini_backend)) : "");   /* (none: the INI setting skein.backend) */
	sk_context_set_option(ps_ctx(), kv);
}

/* the default context with one setting changed (Skein\set_matmul_precision()); false after a thrown error */
bool ps_context_default_set(const char *key, zval *v)
{
	zend_object *o = context_copy(ps_context_default());
	if (!set_one(&ctx_from(o)->s, key, v)) { OBJ_RELEASE(o); return false; }
	ps_context_set_default(o);
	OBJ_RELEASE(o);
	return true;
}

PHP_METHOD(Skein_Context, setDefault)
{
	zend_object *c = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ_OF_CLASS_OR_NULL(c, ps_ce_context) ZEND_PARSE_PARAMETERS_END();
	ps_context_set_default(c);
}

/* a context that pins resolved settings exactly: the "policy" of Graph::stats() (a plan's), or what a Checkpoint recorded */
PHP_METHOD(Skein_Context, fromResolved)
{
	HashTable *r;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(r) ZEND_PARSE_PARAMETERS_END();
	zend_object *o = context_create(ps_ce_context);
	static const char *const pk[] = { "priority", "matmul_precision", "deterministic", "fused_kernels" };
	for (size_t i = 0; i < 4; i++) {
		zval *v = zend_hash_str_find(r, pk[i], strlen(pk[i]));
		if (!v) { OBJ_RELEASE(o); zend_value_error("Context::fromResolved(): '%s' is missing (a resolved policy has priority, matmul_precision, deterministic, fused_kernels)", pk[i]); RETURN_THROWS(); }
		if (!set_one(&ctx_from(o)->s, pk[i], v)) { OBJ_RELEASE(o); RETURN_THROWS(); }
	}
	RETURN_OBJ(o);
}

void ps_context_minit(void)
{
	zend_class_entry ce;
	memcpy(&context_handlers, &std_object_handlers, sizeof context_handlers);
	context_handlers.offset = XtOffsetOf(ps_context, std);
	context_handlers.free_obj = context_free;
	context_handlers.get_gc = context_gc;
	context_handlers.clone_obj = NULL;
	INIT_CLASS_ENTRY(ce, "Skein\\Context", class_Skein_Context_methods);
	ps_ce_context = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_context->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_context->create_object = context_create;
	ZVAL_UNDEF(&default_ctx);
}
