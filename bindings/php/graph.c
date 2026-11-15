/* Skein\Graph, compute(), computeInto(), withInputs(), withBackend(), withDimensions(). */
#include "php_skein.h"
#include "zend_exceptions.h"
#include "zend_smart_str.h"
#include "zend_interfaces.h"
#include "ext/json/php_json.h"
#include "skein_arginfo.h"

zend_class_entry *ps_ce_graph;
static zend_object_handlers graph_handlers;

typedef struct {
	HashTable outs;                      /* name => Expression|Tensor, declared order (the values as given) */
	HashTable ins;                       /* name => Input (not a Parameter), discovery order (or the explicit order) */
	HashTable params;                    /* the Parameters, discovery order */
	HashTable dims;                      /* withDimensions(): name => [min, opt, max] */
	zend_string *backend;
	HashTable *options;                  /* withBackend() */
	sk_graph *g;                         /* with the backend and dimensions applied */
	zval waiter;                         /* withContext(): its context's waiter (UNDEF: none) */
	HashTable *derived;                  /* compute(..., context: $c): the graph under that context, by the context's settings (sk_graph pointers) */
	zend_object std;
} ps_graph;

static ps_graph *graph_from(zend_object *o) { return (ps_graph *)((char *)o - XtOffsetOf(ps_graph, std)); }

static zend_object *graph_create(zend_class_entry *ce)
{
	ps_graph *g = zend_object_alloc(sizeof(ps_graph), ce);

	zend_object_std_init(&g->std, ce);
	g->std.handlers = &graph_handlers;
	zend_hash_init(&g->outs, 4, NULL, ZVAL_PTR_DTOR, 0);
	zend_hash_init(&g->ins, 4, NULL, ZVAL_PTR_DTOR, 0);
	zend_hash_init(&g->params, 4, NULL, ZVAL_PTR_DTOR, 0);
	zend_hash_init(&g->dims, 2, NULL, ZVAL_PTR_DTOR, 0);
	ZVAL_UNDEF(&g->waiter);
	return &g->std;
}

static void graph_free(zend_object *o)
{
	ps_graph *g = graph_from(o);

	zend_hash_destroy(&g->outs);
	zend_hash_destroy(&g->ins);
	zend_hash_destroy(&g->params);
	zend_hash_destroy(&g->dims);
	if (g->backend) zend_string_release(g->backend);
	if (g->options) zend_array_release(g->options);
	if (g->g) sk_graph_release(g->g);
	zval_ptr_dtor(&g->waiter);
	if (g->derived) { zend_hash_destroy(g->derived); FREE_HASHTABLE(g->derived); }
	zend_object_std_dtor(o);
}

static zend_string *out_name(zend_ulong h, zend_string *k) { return k ? zend_string_copy(k) : zend_long_to_str((zend_long)h); }

/* ---- bindings ---- */

static const char *type_name(zval *v) { return zend_zval_type_name(v); }

bool ps_bindings(HashTable *ht, sk_binding **out, uint32_t *n, zend_string ***names, ps_operand **ops)
{
	uint32_t cnt = ht ? zend_hash_num_elements(ht) : 0, i = 0;
	zend_string *k;
	zend_ulong h;
	zval *v;

	*out = cnt ? ecalloc(cnt, sizeof(sk_binding)) : NULL;
	*names = cnt ? ecalloc(cnt, sizeof(zend_string *)) : NULL;
	*ops = cnt ? ecalloc(cnt, sizeof(ps_operand)) : NULL;
	*n = 0;
	if (!cnt) return true;
	ZEND_HASH_FOREACH_KEY_VAL(ht, h, k, v) {
		ZVAL_DEREF(v);
		(*names)[i] = out_name(h, k);
		(*out)[i].name = ZSTR_VAL((*names)[i]);
		if (!ps_operand_from_zval(v, 0, &(*ops)[i])) {
			if (!EG(exception)) zend_type_error("An input can be replaced by a Tensor, an Expression, an int, a float or a bool, %s given", type_name(v));
			*n = i + 1;
			return false;
		}
		(*out)[i].value = ps_operand_value(&(*ops)[i]);
		i++;
	} ZEND_HASH_FOREACH_END();
	*n = i;
	return true;
}

void ps_bindings_free(sk_binding *b, uint32_t n, zend_string **names, ps_operand *ops)
{
	for (uint32_t i = 0; i < n; i++) {
		if (names[i]) zend_string_release(names[i]);
		ps_operand_release(&ops[i]);
	}
	if (b) efree(b);
	if (names) efree(names);
	if (ops) efree(ops);
}

bool ps_bindings_with_parameters(sk_graph *g, HashTable *bindings, bool values, HashTable **out)
{
	const sk_named_expr *ins;
	size_t n;
	HashTable *r = NULL, *named = NULL;

	*out = NULL;
	sk_graph_inputs(g, &ins, &n);
	if (values) for (size_t i = 0; i < n; i++) {   /* an Input with a default value, not given one: its default */
		zend_object *o = sk_expr_binding_data(ins[i].expr);
		if (!ps_defaulted_input(o) || (bindings && zend_symtable_str_exists(bindings, ins[i].name, strlen(ins[i].name)))) continue;
		if (!r) r = bindings ? zend_array_dup(bindings) : zend_new_array(4);
		zval c;
		ZVAL_COPY(&c, &ps_expr_from(o)->dflt);
		zend_symtable_str_update(r, ins[i].name, strlen(ins[i].name), &c);
	}
	if (r) bindings = r;
	if (values && bindings) for (size_t i = 0; i < n; i++) {   /* a hole given a bool, an int or a float: a 0-d Tensor of its declared dtype (else Bool, Int64, Float32) */
		zval *v = zend_symtable_str_find(bindings, ins[i].name, strlen(ins[i].name));
		if (!v || ps_is_parameter(sk_expr_binding_data(ins[i].expr))) continue;
		ZVAL_DEREF(v);
		if (Z_TYPE_P(v) != IS_TRUE && Z_TYPE_P(v) != IS_FALSE && Z_TYPE_P(v) != IS_LONG && Z_TYPE_P(v) != IS_DOUBLE) continue;
		sk_expr_info xi;
		sk_expr_get_info(ins[i].expr, &xi);
		int dt = xi.dtype != SK_DTYPE_UNKNOWN ? (int)xi.dtype : Z_TYPE_P(v) == IS_LONG ? (int)SK_INT64 : Z_TYPE_P(v) == IS_DOUBLE ? (int)SK_FLOAT32 : (int)SK_BOOL;
		zval args[2], t, fn;
		ZVAL_COPY(&args[0], v);
		buffers_dtype_to_zval(dt, &args[1]);
		ZVAL_STRING(&fn, "Buffers\\Tensor::fromArray");
		ZVAL_UNDEF(&t);
		call_user_function(NULL, NULL, &fn, &t, 2, args);
		zval_ptr_dtor(&fn); zval_ptr_dtor(&args[0]); zval_ptr_dtor(&args[1]);
		if (EG(exception)) { zval_ptr_dtor(&t); goto fail; }
		if (!r) r = zend_array_dup(bindings);
		zend_symtable_str_update(r, ins[i].name, strlen(ins[i].name), &t);
	}
	if (r) bindings = r;
	for (size_t i = 0; i < n; i++) {
		zend_object *o = sk_expr_binding_data(ins[i].expr);
		zval c, *by;

		if (ps_source_input(ins[i].name)) {   /* a data source: its Closure called now, at every compute */
			if (!values || (bindings && zend_symtable_str_exists(bindings, ins[i].name, strlen(ins[i].name)))) continue;
			if (!ps_source_value(ins[i].name, &c)) goto fail;
			if (!r) r = bindings ? zend_array_dup(bindings) : zend_new_array(4);
			zend_symtable_str_update(r, ins[i].name, strlen(ins[i].name), &c);
			continue;
		}
		if (values && !ps_is_parameter(o) && ps_unnamed_input(ins[i].name) && !(bindings && zend_symtable_str_exists(bindings, ins[i].name, strlen(ins[i].name)))) {
			zend_value_error("An unnamed Input is still open at compute: give the Input a name (new Input('x')) and fill it by that name, or fill it before: in a chain, or with withInputs() by the Input itself");
			goto fail;
		}
		if (!ps_is_parameter(o)) continue;
		if (!r) r = bindings ? zend_array_dup(bindings) : zend_new_array(4);
		if (zend_symtable_str_exists(r, ins[i].name, strlen(ins[i].name))) continue;   /* (bound by its name in the graph) */
		zend_string *pn = ps_expr_from(o)->pname;
		by = pn && bindings ? zend_symtable_find(bindings, pn) : NULL;
		if (by) {
			bool hole = false;
			for (size_t j = 0; j < n; j++) {
				zend_object *q = sk_expr_binding_data(ins[j].expr);
				if (j != i && ps_is_parameter(q) && ps_expr_from(q)->pname && zend_string_equals(ps_expr_from(q)->pname, pn)) {
					zend_value_error("Two Parameters of this graph are named '%s': give the one to replace by its object (withInputs() of the expression that reads it), or name them apart", ZSTR_VAL(pn));
					goto fail;
				}
				if (!ps_is_parameter(q) && !strcmp(ins[j].name, ZSTR_VAL(pn))) hole = true;
			}
			if (!hole) {
				ZVAL_COPY(&c, by);
				zend_symtable_str_update(r, ins[i].name, strlen(ins[i].name), &c);
				if (!named) named = zend_new_array(2);
				zend_hash_add_empty_element(named, pn);
				continue;
			}
		}
		if (!values) continue;
		zval *v = ps_parameter_value(o);
		if (Z_ISUNDEF_P(v)) { zend_throw_error(NULL, "The Parameter '%s' has no value", pn ? ZSTR_VAL(pn) : ins[i].name); goto fail; }
		{   /* (its value of the dtype and shape it was made with: said by its own name) */
			buffers_tensor_info ti;
			sk_expr_info xi;
			sk_expr_get_info(ins[i].expr, &xi);
			if (buffers_tensor_get_info(Z_OBJ_P(v), &ti) != SUCCESS) goto fail;
			bool same = ti.dtype == (int)xi.dtype && ti.ndim == xi.ndim;
			for (int a = 0; same && a < ti.ndim; a++) same = xi.dims[a].value < 0 || xi.dims[a].value == ti.shape[a];
			if (!same) {
				smart_str w = {0}, h = {0};
				for (int a = 0; a < xi.ndim; a++) { smart_str_appends(&w, a ? ", " : ""); smart_str_append_long(&w, xi.dims[a].value); }
				for (int a = 0; a < ti.ndim; a++) { smart_str_appends(&h, a ? ", " : ""); smart_str_append_long(&h, ti.shape[a]); }
				smart_str_0(&w); smart_str_0(&h);
				zend_value_error("The Parameter '%s' is %s [%s]; its value now is %s [%s] (a Parameter's dtype and shape are fixed: make a new one)",
					pn ? ZSTR_VAL(pn) : ins[i].name, sk_dtype_name((sk_dtype)xi.dtype), w.s ? ZSTR_VAL(w.s) : "", sk_dtype_name((sk_dtype)ti.dtype), h.s ? ZSTR_VAL(h.s) : "");
				smart_str_free(&w); smart_str_free(&h);
				goto fail;
			}
		}
		ZVAL_COPY(&c, v);
		zend_symtable_str_update(r, ins[i].name, strlen(ins[i].name), &c);
	}
	if (named) {
		zend_string *k;
		ZEND_HASH_FOREACH_STR_KEY(named, k) zend_symtable_del(r, k); ZEND_HASH_FOREACH_END();
		zend_array_release(named);
	}
	*out = r;
	return true;
fail:
	if (named) zend_array_release(named);
	if (r) zend_array_release(r);
	return false;
}

/* ---- running ---- */

typedef struct {
	sk_binding *b;
	ps_dl *dl;
	zend_string **names;
	uint32_t n;
} run_inputs;

/* the inputs of a run: Tensors as borrowed DLPack tensors (the array holds the objects for the call). A value that is not a Tensor is an
 * error if it names an input of the graph (else the graph reports it as an unknown input). */
static bool run_inputs_make(HashTable *ht, sk_graph *g, run_inputs *ri)
{
	uint32_t cnt = ht ? zend_hash_num_elements(ht) : 0;
	zend_string *k;
	zend_ulong h;
	zval *v;

	memset(ri, 0, sizeof *ri);
	if (!cnt) return true;
	ri->b = ecalloc(cnt, sizeof(sk_binding));
	ri->dl = ecalloc(cnt, sizeof(ps_dl));
	ri->names = ecalloc(cnt, sizeof(zend_string *));
	ZEND_HASH_FOREACH_KEY_VAL(ht, h, k, v) {
		uint32_t i = ri->n;

		ZVAL_DEREF(v);
		ri->names[i] = out_name(h, k);
		ri->n++;
		ri->b[i].name = ZSTR_VAL(ri->names[i]);
		if (Z_TYPE_P(v) == IS_OBJECT && buffers_is_tensor(Z_OBJ_P(v))) {
			if (!ps_tensor_dlpack(Z_OBJ_P(v), &ri->dl[i])) return false;
			ri->b[i].value.kind = SK_VALUE_TENSOR;
			ri->b[i].value.u.tensor = &ri->dl[i].m;
		} else {
			const sk_named_expr *ins;
			size_t nin;

			sk_graph_inputs(g, &ins, &nin);
			for (size_t q = 0; q < nin; q++) {
				if (!strcmp(ins[q].name, ri->b[i].name)) {
					zend_type_error("Input '%s' must be a Buffers\\Tensor, %s given", ri->b[i].name, zend_zval_type_name(v));
					return false;
				}
			}
			ri->b[i].value.kind = SK_VALUE_INT;   /* not an input: reported as unknown */
		}
	} ZEND_HASH_FOREACH_END();
	return true;
}

static void run_inputs_free(run_inputs *ri)
{
	for (uint32_t i = 0; i < ri->n; i++) zend_string_release(ri->names[i]);
	if (ri->b) efree(ri->b);
	if (ri->dl) efree(ri->dl);
	if (ri->names) efree(ri->names);
}

/* the INI setting skein.backend, as the context's default backend (checked when it changes) */
static bool apply_ini_backend(void)
{
	static __thread char last[128];
	const char *ini = PSG(ini_backend) ? ZSTR_VAL(PSG(ini_backend)) : "";
	char kv[160];

	if (!strcmp(ini, last)) return true;
	if (*ini) {
		const char *const *names;
		size_t n;
		bool found = false;

		sk_backends(ps_ctx(), &names, &n);
		for (size_t i = 0; i < n; i++) if (!strcmp(names[i], ini)) found = true;
		if (!found) { zend_value_error("The INI setting skein.backend names an unknown backend '%s'", ini); return false; }
	}
	snprintf(kv, sizeof kv, "default_backend=%s", ini);
	sk_context_set_option(ps_ctx(), kv);
	snprintf(last, sizeof last, "%s", ini);
	return true;
}

static int64_t async_min_ns(HashTable *options)
{
	zval *o;

	if (!ps_waiter() || !EG(active_fiber)) return INT64_MAX;
	if (options && (o = zend_hash_str_find(options, "async_min_ns", sizeof("async_min_ns") - 1))) return (int64_t)zval_get_long(o);
	return -1;
}

/* ---- eager mode (Skein\eager()) ---- */

bool ps_eager_spec(sk_backend_spec *spec)
{
	if (!PSG(eager_backend)) return false;
	memset(spec, 0, sizeof *spec);
	spec->struct_size = sizeof *spec;
	spec->backend = ZSTR_VAL(PSG(eager_backend));
	spec->options = (const char *const *)PSG(eager_opts);
	spec->noptions = PSG(neager_opts);
	return true;
}

const DLManagedTensorVersioned *ps_eager_value(sk_expr *e, bool quiet)
{
	sk_backend_spec spec;
	const DLManagedTensorVersioned *v = NULL;
	if (!ps_eager_spec(&spec)) {   /* (not in eager mode: the reference backend, for a value asked for) */
		memset(&spec, 0, sizeof spec);
		spec.struct_size = sizeof spec;
		spec.backend = "reference";
	}
	sk_status st = sk_expr_eager(e, PSG(eager_b), PSG(eager_n), &spec, PSG(eager_gen) + 1, &v);
	if (st == SK_OK) return v;
	if (quiet && st == SK_E_VALUE && strstr(sk_last_error()->message ? sk_last_error()->message : "", "no value for the input")) return NULL;   /* (not computable yet) */
	ps_throw();
	return NULL;
}

typedef struct { DLManagedTensorVersioned m; int64_t shape[BUFFERS_MAX_NDIM]; } host_copy_t;
static void host_copy_free(DLManagedTensorVersioned *m) { efree(m->dl_tensor.data); efree(m->manager_ctx); }

DLManagedTensorVersioned *ps_host_copy(const DLManagedTensorVersioned *v)
{
	const DLTensor *t = &v->dl_tensor;
	if (t->device.device_type != kDLCPU) {
		DLManagedTensorVersioned *h = NULL;
		if (sk_transfer(ps_ctx(), v, "cpu", &h) != SK_OK) { ps_throw(); return NULL; }
		return h;
	}
	host_copy_t *c = ecalloc(1, sizeof *c);
	int64_t n = 1;
	for (int i = 0; i < t->ndim; i++) { c->shape[i] = t->shape[i]; n *= t->shape[i]; }
	c->m = *v;
	c->m.manager_ctx = c;
	c->m.deleter = host_copy_free;
	c->m.flags = 0;
	c->m.dl_tensor.shape = c->shape;
	c->m.dl_tensor.strides = NULL;
	c->m.dl_tensor.byte_offset = 0;
	size_t bytes = (size_t)((n * t->dtype.bits + 7) / 8);
	c->m.dl_tensor.data = ecalloc(1, bytes ? bytes : 1);
	if (sk_copy(ps_ctx(), &c->m, v) != SK_OK) { host_copy_free(&c->m); ps_throw(); return NULL; }
	return &c->m;
}

/* Runs graph g for the requested outputs (names[nreq]); values[i] is what the caller sees as output i (an Expression or a Tensor, for
 * aliasing: an output that is a Tensor, or an Input, is returned as that very object). into: destinations (computeInto) or NULL.
 * single: return the one result instead of a list. */
static void run_graph(sk_graph *g, HashTable *options, HashTable *bindings, const char **names, zval *values, uint32_t nreq, zend_object **into, bool single, zval *return_value)
{
	run_inputs ri;
	sk_run_options o;
	sk_job *job = NULL;
	sk_job_state state;
	ps_dl *dst = NULL;
	DLManagedTensorVersioned **dstp = NULL, **res = NULL;
	zval *waiter;

	HashTable *withp = NULL;
	memset(&ri, 0, sizeof ri);
	if (!apply_ini_backend() || !ps_bindings_with_parameters(g, bindings, true, &withp)) goto out;
	if (withp) bindings = withp;
	if (!run_inputs_make(bindings, g, &ri)) goto out;
	memset(&o, 0, sizeof o);
	o.struct_size = sizeof o;
	o.outputs = names;
	o.noutputs = nreq;
	o.async_min_ns = async_min_ns(options);
	if (into) {
		dst = ecalloc(nreq ? nreq : 1, sizeof(ps_dl));
		dstp = ecalloc(nreq ? nreq : 1, sizeof(DLManagedTensorVersioned *));
		for (uint32_t i = 0; i < nreq; i++) {
			if (!ps_tensor_dlpack(into[i], &dst[i])) goto out;
			dstp[i] = &dst[i].m;
		}
		o.into = dstp;
		o.ninto = nreq;
	}
	sk_backend_spec es;
	const char *bname = NULL;
	if (ps_eager_spec(&es)) {   /* eager mode: one operation at a time on its backend (sk_graph_eager) */
		sk_eager_options eo;
		memset(&eo, 0, sizeof eo);
		eo.struct_size = sizeof eo; eo.backend = &es; eo.outputs = names; eo.noutputs = nreq;
		res = ecalloc(nreq ? nreq : 1, sizeof(DLManagedTensorVersioned *));
		if (sk_graph_eager(g, ri.b, ri.n, &eo, res, nreq) != SK_OK) { ps_throw(); efree(res); res = NULL; goto out; }
		if (into) {
			sk_status cs = SK_OK;
			for (uint32_t i = 0; i < nreq; i++) {
				if (cs == SK_OK && res[i]) cs = sk_copy(ps_ctx(), dstp[i], res[i]);
				if (res[i] && res[i]->deleter) res[i]->deleter(res[i]);
			}
			efree(res); res = NULL;
			if (cs != SK_OK) ps_throw();
			goto out;
		}
		bname = es.backend;
	} else {
	if (sk_run(g, ri.b, ri.n, &o, &job) != SK_OK) { ps_throw(); goto out; }
	if (sk_job_poll(job, &state) != SK_OK && state != SK_JOB_RUNNING) { ps_throw(); goto out; }
	if (state == SK_JOB_RUNNING) {
		waiter = ps_waiter();
		if (waiter) { if (!ps_job_wait_with(job, waiter)) goto out; }
		if (sk_job_wait(job, -1, &state) != SK_OK) { ps_throw(); goto out; }
	}
	if (into) goto out;
	res = ecalloc(nreq ? nreq : 1, sizeof(DLManagedTensorVersioned *));
	if (sk_job_results(job, res, nreq) != SK_OK) { ps_throw(); efree(res); res = NULL; goto out; }
	bname = sk_job_backend(job);
	}
	if (!single) array_init_size(return_value, nreq);
	{
		zval *made = ecalloc(nreq ? nreq : 1, sizeof(zval));
		bool ok = true;

		for (uint32_t i = 0; i < nreq; i++) {
			zval *val = &values[i], z;
			sk_expr_info info;

			ZVAL_UNDEF(&z);
			ZVAL_UNDEF(&made[i]);
			if (Z_TYPE_P(val) == IS_OBJECT && buffers_is_tensor(Z_OBJ_P(val))) {   /* a Tensor output: itself */
				ZVAL_COPY(&z, val);
			} else {
				sk_expr *e = ps_expr_from(Z_OBJ_P(val))->e;

				sk_expr_get_info(e, &info);
				if (!strcmp(info.op_name, "input")) {   /* an Input output: the bound Tensor itself */
					zval *b = bindings ? zend_symtable_str_find(bindings, info.name, strlen(info.name)) : NULL;
					if (b) { ZVAL_DEREF(b); ZVAL_COPY(&z, b); }
				}
				if (Z_ISUNDEF(z)) {
					for (uint32_t j = 0; j < i; j++) {   /* an output requested twice is one tensor */
						if (!Z_ISUNDEF(made[j]) && Z_OBJ(values[j]) == Z_OBJ_P(val)) { ZVAL_COPY(&z, &made[j]); break; }
					}
				}
				if (Z_ISUNDEF(z) && ok) {
					zend_object *t = ps_tensor_from_dlpack(res[i], bname);
					res[i] = NULL;
					if (!t) ok = false;
					else { ZVAL_OBJ(&z, t); ZVAL_COPY(&made[i], &z); }
				}
			}
			if (res[i] && res[i]->deleter) res[i]->deleter(res[i]);   /* a view of an alias: not needed */
			res[i] = NULL;
			if (!ok) { zval_ptr_dtor(&z); continue; }
			if (single) { if (i == 0) ZVAL_COPY_VALUE(return_value, &z); else zval_ptr_dtor(&z); }
			else add_next_index_zval(return_value, &z);
		}
		for (uint32_t i = 0; i < nreq; i++) zval_ptr_dtor(&made[i]);
		efree(made);
		if (!ok) { zval_ptr_dtor(return_value); ZVAL_UNDEF(return_value); }
	}
	efree(res);
	res = NULL;
out:
	if (job) sk_job_release(job);
	run_inputs_free(&ri);
	if (withp) zend_array_release(withp);
	if (dst) efree(dst);
	if (dstp) efree(dstp);
}

/* the graph Expression::compute() runs for x: one per recipe (and default context) for the request, so that the calls of fibers computing one
 * recipe (this Expression, or one built alike on the same Parameters and tensors) share its plan and its queue and coalesce as Graph::compute()'s
 * do (round 58). A new reference; NULL after throwing */
static sk_graph *expr_compute_graph(ps_expr *x)
{
	sk_graph *sg;
	if (!x->rkey) x->rkey = ps_recipe_key(x->e);
	HashTable *ds = ps_context_default_spec();   /* (an expression has no backend of its own) */
	smart_str key = {0};
	smart_str_append(&key, x->rkey);
	if (ds) { zval dz; ZVAL_ARR(&dz, ds); smart_str_appendc(&key, '|'); php_json_encode(&key, &dz, 0); }
	smart_str_0(&key);
	sg = zend_hash_find_ptr(&PSG(expr_graphs), key.s);
	if (sg) { sk_graph_retain(sg); smart_str_free(&key); if (ds) zend_array_release(ds); return sg; }
	sk_graph *base;
	sk_named_expr out = { "result", x->e };
	if (sk_graph_create(ps_ctx(), &out, 1, NULL, 0, &base) != SK_OK) { ps_throw(); smart_str_free(&key); if (ds) zend_array_release(ds); return NULL; }
	if (ds) { sg = ps_context_apply(base, ds); sk_graph_release(base); zend_array_release(ds); }
	else sg = base;
	if (!sg) { smart_str_free(&key); return NULL; }
	if (zend_hash_num_elements(&PSG(expr_graphs)) >= 1024) zend_hash_clean(&PSG(expr_graphs));   /* (a bound: recipes made anew each time) */
	sk_graph_retain(sg);
	zend_hash_update_ptr(&PSG(expr_graphs), key.s, sg);
	smart_str_free(&key);
	return sg;
}

/* Expression::stats(): the counters of the graph compute() runs (Graph::stats()'s) */
PHP_METHOD(Skein_Expression, stats)
{
	char *json = NULL;
	ZEND_PARSE_PARAMETERS_NONE();
	ps_expr *x = ps_expr_from(Z_OBJ_P(ZEND_THIS));
	if (!x->e) { zend_throw_error(NULL, "This Expression was not built"); RETURN_THROWS(); }
	sk_graph *sg = expr_compute_graph(x);
	if (!sg) RETURN_THROWS();
	sk_status st = sk_graph_stats(sg, &json);
	sk_graph_release(sg);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

void ps_compute_expr(zend_object *self, HashTable *bindings, zend_object *into, zval *return_value)
{
	ps_expr *x = ps_expr_from(self);
	const char *names[1] = { "result" };
	zval val, unused;
	sk_graph *sg = expr_compute_graph(x);

	if (!sg) return;
	HashTable *ds = ps_context_default_spec();   /* (the default context's backend options: async_min_ns, as a Graph's withBackend() options) */
	zval *dopts = ds ? zend_hash_str_find(ds, "options", sizeof("options") - 1) : NULL;
	ZVAL_OBJ(&val, self);
	ZVAL_UNDEF(&unused);
	run_graph(sg, dopts && Z_TYPE_P(dopts) == IS_ARRAY ? Z_ARRVAL_P(dopts) : NULL, bindings, names, &val, 1, into ? &into : NULL, true, return_value ? return_value : &unused);
	if (ds) zend_array_release(ds);
	sk_graph_release(sg);
	if (!return_value) zval_ptr_dtor(&unused);
}

sk_expr *ps_expr_with_inputs(sk_expr *e, HashTable *bindings)
{
	sk_binding *b;
	uint32_t n;
	zend_string **names;
	ps_operand *ops;
	sk_expr *r = NULL;
	sk_graph *g;
	HashTable *withp = NULL;
	sk_named_expr out = { "result", e };

	if (sk_graph_create(ps_ctx(), &out, 1, NULL, 0, &g) != SK_OK) { ps_throw(); return NULL; }   /* (its inputs: a Parameter's name stands for it) */
	bool ok = ps_bindings_with_parameters(g, bindings, false, &withp);
	sk_graph_release(g);
	if (!ok) return NULL;
	if (ps_bindings(withp ? withp : bindings, &b, &n, &names, &ops) && sk_expr_with_inputs(e, b, n, &r) != SK_OK) { ps_throw(); r = NULL; }
	ps_bindings_free(b, n, names, ops);
	if (withp) zend_array_release(withp);
	return r;
}

/* ---- the Graph ---- */

/* fills g->ins from the libskein graph's inputs */
static void graph_fill_inputs(ps_graph *g)
{
	const sk_named_expr *ins;
	size_t n;

	zend_hash_clean(&g->ins);
	zend_hash_clean(&g->params);
	sk_graph_inputs(g->g, &ins, &n);
	for (size_t i = 0; i < n; i++) {
		zval z;

		if (ps_source_input(ins[i].name)) continue;   /* (a data source fills itself) */
		ZVAL_OBJ(&z, ps_expr_object(ins[i].expr));
		if (ps_is_parameter(Z_OBJ(z))) zend_hash_next_index_insert(&g->params, &z);
		else zend_symtable_str_update(&g->ins, ins[i].name, strlen(ins[i].name), &z);
	}
}

/* the expression of an output value (Expression or Tensor): a new reference */
static sk_expr *value_expr(zval *v)
{
	ps_operand o;

	if (!ps_operand_from_zval(v, 0, &o)) return NULL;
	return o.e;
}

PHP_METHOD(Skein_Graph, __construct)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *outs, *explicit_ins = NULL;
	zend_string *k;
	zend_ulong h;
	zval *v;
	uint32_t n, i = 0;
	sk_named_expr *ne;
	zend_string **nm;
	sk_expr **ins = NULL;
	uint32_t nins = 0;
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(1, 2)
		Z_PARAM_ARRAY_HT(outs)
		Z_PARAM_OPTIONAL
		Z_PARAM_ARRAY_HT_OR_NULL(explicit_ins)
	ZEND_PARSE_PARAMETERS_END();

	if (g->g) { zend_throw_error(NULL, "Graph is already constructed"); RETURN_THROWS(); }
	ZEND_HASH_FOREACH_KEY_VAL(outs, h, k, v) {
		zend_string *name = out_name(h, k);
		zval z;

		ZVAL_DEREF(v);
		if (Z_TYPE_P(v) != IS_OBJECT || !(ps_is_expr(Z_OBJ_P(v)) || buffers_is_tensor(Z_OBJ_P(v)))) {
			zend_type_error("Output '%s' must be a Skein\\Expression or a Buffers\\Tensor, %s given", ZSTR_VAL(name), zend_zval_type_name(v));
			zend_string_release(name);
			RETURN_THROWS();
		}
		ZVAL_COPY(&z, v);
		zend_symtable_update(&g->outs, name, &z);
		zend_string_release(name);
	} ZEND_HASH_FOREACH_END();
	n = zend_hash_num_elements(&g->outs);
	ne = ecalloc(n ? n : 1, sizeof *ne);
	nm = ecalloc(n ? n : 1, sizeof *nm);
	ZEND_HASH_FOREACH_KEY_VAL(&g->outs, h, k, v) {
		nm[i] = out_name(h, k);
		ne[i].name = ZSTR_VAL(nm[i]);
		ne[i].expr = value_expr(v);
		if (!ne[i].expr) { i++; goto fail; }
		i++;
	} ZEND_HASH_FOREACH_END();
	if (explicit_ins) {
		zval *e;

		ins = ecalloc(zend_hash_num_elements(explicit_ins) + 1, sizeof *ins);
		ZEND_HASH_FOREACH_VAL(explicit_ins, e) {
			ZVAL_DEREF(e);
			if (Z_TYPE_P(e) != IS_OBJECT || !instanceof_function(Z_OBJCE_P(e), ps_ce_input) || !ps_expr_from(Z_OBJ_P(e))->e) {
				zend_type_error("The inputs must be a list of Skein\\Input objects, %s given", zend_zval_type_name(e));
				goto fail;
			}
			ins[nins++] = ps_expr_from(Z_OBJ_P(e))->e;
		} ZEND_HASH_FOREACH_END();
	}
	st = sk_graph_create(ps_ctx(), ne, n, explicit_ins ? ins : NULL, nins, &g->g);
	if (st != SK_OK) { ps_throw(); g->g = NULL; goto fail; }
	graph_fill_inputs(g);
fail:
	for (uint32_t q = 0; q < i; q++) { if (ne[q].expr) sk_expr_release(ne[q].expr); zend_string_release(nm[q]); }
	efree(ne); efree(nm);
	if (ins) efree(ins);
}

static sk_graph *graph_of(zval *this_ptr)
{
	ps_graph *g = graph_from(Z_OBJ_P(this_ptr));

	if (!g->g) zend_throw_error(NULL, "This Graph was not constructed");
	return g->g;
}

/* the position of output `name` in declared order, -1 if there is none */
static zval *find_output(ps_graph *g, zend_string *name)
{
	return zend_symtable_find(&g->outs, name);
}

static void derived_dtor(zval *z) { sk_graph_release((sk_graph *)Z_PTR_P(z)); }

/* the libskein graph that runs, retained; the waiter of the run in *waiter; NULL after a thrown error. A graph without a backend of its own (no
 * withBackend(), no context that sets one) runs where the default context says (its backend, options, devices, placement): a graph derived for
 * those settings (kept; it starts with this graph's configured settings, and config() changes both). */
static sk_graph *graph_under(ps_graph *g, zval **waiter)
{
	*waiter = Z_TYPE(g->waiter) != IS_UNDEF ? &g->waiter : NULL;
	HashTable *s = !g->backend ? ps_context_default_spec() : NULL;
	if (!s) { sk_graph_retain(g->g); return g->g; }
	zend_string *k = ps_context_key(s);
	sk_graph *d = NULL;
	if (!g->derived) { ALLOC_HASHTABLE(g->derived); zend_hash_init(g->derived, 2, NULL, derived_dtor, 0); }
	zval *hit = zend_hash_find(g->derived, k);
	if (hit) { d = Z_PTR_P(hit); sk_graph_retain(d); }
	else if ((d = ps_context_apply(g->g, s))) {
		if (zend_hash_num_elements(g->derived) >= 16) zend_hash_clean(g->derived);
		sk_graph_retain(d);
		zend_hash_add_ptr(g->derived, k, d);
	}
	zend_string_release(k);
	zend_array_release(s);
	return d;
}

PHP_METHOD(Skein_Graph, compute)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *bindings;
	zval *names = NULL, *z, *values;
	int nnames = 0;
	uint32_t nreq, i = 0;
	const char **req;
	zend_string **reqs;
	zend_string *k;
	zend_ulong h;

	ZEND_PARSE_PARAMETERS_START(1, -1)
		Z_PARAM_ARRAY_HT(bindings)
		Z_PARAM_VARIADIC('*', names, nnames)
	ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	nreq = nnames ? (uint32_t)nnames : zend_hash_num_elements(&g->outs);
	req = ecalloc(nreq ? nreq : 1, sizeof(char *));
	reqs = ecalloc(nreq ? nreq : 1, sizeof(zend_string *));
	values = ecalloc(nreq ? nreq : 1, sizeof(zval));
	if (nnames) {
		for (int q = 0; q < nnames; q++) {
			if (Z_TYPE(names[q]) != IS_STRING) { zend_argument_type_error(q + 2, "must be of type string, %s given", zend_zval_type_name(&names[q])); goto out; }
			if (!(z = find_output(g, Z_STR(names[q])))) { zend_value_error("Unknown output '%s'", Z_STRVAL(names[q])); goto out; }
			reqs[i] = zend_string_copy(Z_STR(names[q]));
			ZVAL_COPY_VALUE(&values[i], z);
			req[i] = ZSTR_VAL(reqs[i]);
			i++;
		}
	} else {
		ZEND_HASH_FOREACH_KEY_VAL(&g->outs, h, k, z) {
			reqs[i] = out_name(h, k);
			ZVAL_COPY_VALUE(&values[i], z);
			req[i] = ZSTR_VAL(reqs[i]);
			i++;
		} ZEND_HASH_FOREACH_END();
	}
	{
		zval *w;
		sk_graph *sg = graph_under(g, &w);
		if (!sg) goto out;
		zval *prev = PSG(call_waiter);
		PSG(call_waiter) = w;
		run_graph(sg, g->options, bindings, req, values, nreq, NULL, false, return_value);
		PSG(call_waiter) = prev;
		sk_graph_release(sg);
	}
out:
	for (uint32_t q = 0; q < i; q++) zend_string_release(reqs[q]);
	efree(req); efree(reqs); efree(values);
}

PHP_METHOD(Skein_Graph, computeInto)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *outputs, *bindings;
	uint32_t nreq, i = 0;
	const char **req;
	zend_string **reqs;
	zend_object **into;
	zval *values, *z, *found, unused;
	zend_string *key;
	zend_ulong h;

	ZEND_PARSE_PARAMETERS_START(2, 2)
		Z_PARAM_ARRAY_HT(outputs)
		Z_PARAM_ARRAY_HT(bindings)
	ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	nreq = zend_hash_num_elements(outputs);
	if (!nreq) return;
	req = ecalloc(nreq, sizeof(char *));
	reqs = ecalloc(nreq, sizeof(zend_string *));
	into = ecalloc(nreq, sizeof(zend_object *));
	values = ecalloc(nreq, sizeof(zval));
	ZEND_HASH_FOREACH_KEY_VAL(outputs, h, key, z) {
		ZVAL_DEREF(z);
		if (Z_TYPE_P(z) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(z))) {
			zend_argument_type_error(1, "must map output names to Buffers\\Tensor objects, %s given", zend_zval_type_name(z));
			goto out;
		}
		reqs[i] = out_name(h, key);
		if (!(found = find_output(g, reqs[i]))) { zend_value_error("Unknown output '%s'", ZSTR_VAL(reqs[i])); i++; goto out; }
		req[i] = ZSTR_VAL(reqs[i]);
		ZVAL_COPY_VALUE(&values[i], found);
		into[i] = Z_OBJ_P(z);
		i++;
	} ZEND_HASH_FOREACH_END();
	ZVAL_UNDEF(&unused);
	{
		zval *w;
		sk_graph *sg = graph_under(g, &w);
		if (!sg) goto out;
		zval *prev = PSG(call_waiter);
		PSG(call_waiter) = w;
		run_graph(sg, g->options, bindings, req, values, nreq, into, false, &unused);
		PSG(call_waiter) = prev;
		sk_graph_release(sg);
	}
	zval_ptr_dtor(&unused);
out:
	for (uint32_t q = 0; q < i; q++) zend_string_release(reqs[q]);
	efree(req); efree(reqs); efree(into); efree(values);
}

/* a new Graph object with the same outputs and the libskein graph `sg` (taken) */
static zend_object *graph_derive(ps_graph *src, sk_graph *sg, bool same_outputs)
{
	zval obj;
	ps_graph *n;

	object_init_ex(&obj, ps_ce_graph);
	n = graph_from(Z_OBJ(obj));
	if (same_outputs) zend_hash_copy(&n->outs, &src->outs, zval_add_ref);
	zend_hash_copy(&n->dims, &src->dims, zval_add_ref);
	if (src->backend) n->backend = zend_string_copy(src->backend);
	if (src->options) n->options = zend_array_dup(src->options);
	if (Z_TYPE(src->waiter) != IS_UNDEF) ZVAL_COPY(&n->waiter, &src->waiter);
	n->g = sg;
	graph_fill_inputs(n);
	return Z_OBJ(obj);
}

PHP_METHOD(Skein_Graph, withInputs)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *ht;
	sk_binding *b;
	uint32_t n;
	zend_string **names;
	ps_operand *ops;
	sk_graph *ng = NULL;
	zend_object *r;
	const sk_named_expr *outs;
	size_t nout, i = 0;
	zend_string *k;
	zend_ulong h;
	zval *v;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(ht) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	HashTable *withp = NULL;
	if (!ps_bindings_with_parameters(g->g, ht, false, &withp)) RETURN_THROWS();
	if (withp) ht = withp;
	if (!ps_bindings(ht, &b, &n, &names, &ops) || sk_graph_with_inputs(g->g, b, n, &ng) != SK_OK) {
		if (!EG(exception)) ps_throw();
		ps_bindings_free(b, n, names, ops);
		if (withp) zend_array_release(withp);
		RETURN_THROWS();
	}
	ps_bindings_free(b, n, names, ops);
	if (withp) zend_array_release(withp);
	r = graph_derive(g, ng, false);
	sk_graph_outputs(ng, &outs, &nout);
	ZEND_HASH_FOREACH_KEY_VAL(&g->outs, h, k, v) {   /* the outputs, keyed as before */
		zval z;

		(void)v;
		ps_expr_to_zval(outs[i++].expr, &z);
		if (k) zend_hash_update(&graph_from(r)->outs, k, &z);
		else zend_hash_index_update(&graph_from(r)->outs, h, &z);
	} ZEND_HASH_FOREACH_END();
	RETURN_OBJ(r);
}

/* "key=<json>" options from a PHP array */
bool ps_encode_options(HashTable *options, char ***out, size_t *n)
{
	zend_string *k;
	zend_ulong h;
	zval *v;
	size_t i = 0;

	*n = options ? zend_hash_num_elements(options) : 0;
	*out = *n ? ecalloc(*n, sizeof(char *)) : NULL;
	if (!*n) return true;
	ZEND_HASH_FOREACH_KEY_VAL(options, h, k, v) {
		smart_str s = {0};
		zend_string *name = out_name(h, k);

		smart_str_append(&s, name);
		smart_str_appendc(&s, '=');
		zend_string_release(name);
		if (php_json_encode(&s, v, PHP_JSON_UNESCAPED_SLASHES | PHP_JSON_UNESCAPED_UNICODE | PHP_JSON_PRESERVE_ZERO_FRACTION) == FAILURE) {
			smart_str_free(&s);
			zend_value_error("withBackend(): option '%s' cannot be encoded", k ? ZSTR_VAL(k) : "?");
			*n = i;
			return false;
		}
		smart_str_0(&s);
		(*out)[i++] = estrndup(ZSTR_VAL(s.s), ZSTR_LEN(s.s));
		smart_str_free(&s);
	} ZEND_HASH_FOREACH_END();
	return true;
}

void ps_free_options(char **o, size_t n) { for (size_t i = 0; i < n; i++) efree(o[i]); if (o) efree(o); }

PHP_METHOD(Skein_Graph, placement)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *inputs = NULL;
	sk_binding *b = NULL;
	uint32_t n = 0;
	zend_string **names = NULL;
	ps_operand *ops = NULL;
	char *json = NULL;
	sk_status st;

	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	if (inputs && !ps_bindings(inputs, &b, &n, &names, &ops)) RETURN_THROWS();
	st = sk_graph_placement(g->g, b, n, &json);
	if (inputs) ps_bindings_free(b, n, names, ops);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

/* ---- debugging: eager runs, taps, labels, the NaN finder ---- */

typedef struct { zend_fcall_info fci; zend_fcall_info_cache fcc; bool have; bool failed; } eager_cb;

static int eager_value_cb(void *user, const sk_expr *node, const char *label, const DLManagedTensorVersioned *value)
{
	eager_cb *c = user;
	sk_expr_info info;
	zval args[3], rv;
	if (!c->have || c->failed) return c->failed;
	sk_expr_get_info(node, &info);
	DLManagedTensorVersioned *h = ps_host_copy(value);
	if (!h) { c->failed = true; return 1; }
	zend_object *t = ps_tensor_from_dlpack(h, "cpu");
	if (!t) { c->failed = true; return 1; }
	if (label) ZVAL_STRING(&args[0], label); else ZVAL_NULL(&args[0]);
	ZVAL_STRING(&args[1], info.op_name);
	ZVAL_OBJ(&args[2], t);
	c->fci.params = args; c->fci.param_count = 3; c->fci.retval = &rv;
	ZVAL_UNDEF(&rv);
	int stop = 0;
	if (zend_call_function(&c->fci, &c->fcc) != SUCCESS || EG(exception)) { c->failed = true; stop = 1; }
	else if (zend_is_true(&rv)) stop = 1;
	zval_ptr_dtor(&rv);
	for (int i = 0; i < 3; i++) zval_ptr_dtor(&args[i]);
	return stop;
}

static bool spec_of(zend_string *backend, HashTable *options, sk_backend_spec *spec, char ***opts, size_t *nopts)
{
	*opts = NULL; *nopts = 0;
	if (!ps_encode_options(options, opts, nopts)) return false;
	memset(spec, 0, sizeof *spec);
	spec->struct_size = sizeof *spec;
	spec->backend = backend ? ZSTR_VAL(backend) : "reference";
	spec->options = (const char *const *)*opts;
	spec->noptions = *nopts;
	return true;
}

PHP_METHOD(Skein_Graph, eager)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *bindings, *options = NULL;
	zend_string *backend = NULL;
	eager_cb cb;
	memset(&cb, 0, sizeof cb);
	ZEND_PARSE_PARAMETERS_START(1, 4) Z_PARAM_ARRAY_HT(bindings) Z_PARAM_OPTIONAL Z_PARAM_FUNC_OR_NULL(cb.fci, cb.fcc) Z_PARAM_STR_OR_NULL(backend) Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	cb.have = ZEND_FCI_INITIALIZED(cb.fci);
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	sk_backend_spec spec;
	char **opts; size_t nopts;
	if (!spec_of(backend, options, &spec, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	run_inputs ri;
	HashTable *withp = NULL;
	memset(&ri, 0, sizeof ri);
	if (!ps_bindings_with_parameters(g->g, bindings, true, &withp) || !run_inputs_make(withp ? withp : bindings, g->g, &ri)) { run_inputs_free(&ri); if (withp) zend_array_release(withp); ps_free_options(opts, nopts); RETURN_THROWS(); }
	const sk_named_expr *outs; size_t n;
	sk_graph_outputs(g->g, &outs, &n);
	DLManagedTensorVersioned **res = ecalloc(n ? n : 1, sizeof *res);
	sk_eager_options eo;
	memset(&eo, 0, sizeof eo);
	eo.struct_size = sizeof eo; eo.backend = &spec; eo.on_value = eager_value_cb; eo.user = &cb;
	sk_status st = sk_graph_eager(g->g, ri.b, ri.n, &eo, res, n);
	if (st != SK_OK && !(cb.failed && EG(exception))) ps_throw();
	if (st == SK_OK) {
		array_init_size(return_value, (uint32_t)n);
		for (size_t i = 0; i < n; i++) {
			DLManagedTensorVersioned *h = ps_host_copy(res[i]);
			if (res[i]->deleter) res[i]->deleter(res[i]);
			zend_object *t = h ? ps_tensor_from_dlpack(h, "cpu") : NULL;
			if (!t) { zval_ptr_dtor(return_value); ZVAL_UNDEF(return_value); for (size_t j = i + 1; j < n; j++) if (res[j]->deleter) res[j]->deleter(res[j]); break; }
			zval tz;
			ZVAL_OBJ(&tz, t);
			add_assoc_zval(return_value, outs[i].name, &tz);
		}
	}
	efree(res);
	run_inputs_free(&ri);
	if (withp) zend_array_release(withp);
	ps_free_options(opts, nopts);
	if (EG(exception)) RETURN_THROWS();
}

PHP_METHOD(Skein_Graph, labels)
{
	char *json = NULL;
	ZEND_PARSE_PARAMETERS_NONE();
	sk_graph *g = graph_of(ZEND_THIS);
	if (!g) RETURN_THROWS();
	if (sk_graph_labels(g, &json) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

PHP_METHOD(Skein_Graph, withTaps)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *labels;
	zval *z, outs, obj;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(labels) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	array_init(&outs);
	zend_hash_copy(Z_ARRVAL(outs), &g->outs, zval_add_ref);
	ZEND_HASH_FOREACH_VAL(labels, z) {
		sk_expr *e = NULL;
		if (Z_TYPE_P(z) != IS_STRING) { zval_ptr_dtor(&outs); zend_argument_type_error(1, "must list labels (strings)"); RETURN_THROWS(); }
		if (sk_graph_find_label(g->g, Z_STRVAL_P(z), &e) != SK_OK) { zval_ptr_dtor(&outs); ps_throw(); RETURN_THROWS(); }
		if (!e) { zval_ptr_dtor(&outs); zend_value_error("No value of the graph is labelled '%s' (Skein\\tap(); Graph::labels() lists them)", Z_STRVAL_P(z)); RETURN_THROWS(); }
		if (zend_symtable_exists(Z_ARRVAL(outs), Z_STR_P(z))) { zval_ptr_dtor(&outs); zend_value_error("The tap '%s' has the name of an output", Z_STRVAL_P(z)); RETURN_THROWS(); }
		zval v;
		ZVAL_OBJ(&v, ps_expr_object(e));
		zend_symtable_update(Z_ARRVAL(outs), Z_STR_P(z), &v);
	} ZEND_HASH_FOREACH_END();
	object_init_ex(&obj, ps_ce_graph);
	zend_call_known_instance_method_with_1_params(ps_ce_graph->constructor, Z_OBJ(obj), NULL, &outs);
	zval_ptr_dtor(&outs);
	if (EG(exception)) { zval_ptr_dtor(&obj); RETURN_THROWS(); }
	if (g->backend) {   /* the same backend and options */
		zval name, opt, r;
		ZVAL_STR_COPY(&name, g->backend);
		if (g->options) ZVAL_ARR(&opt, zend_array_dup(g->options)); else array_init(&opt);
		zend_call_method_with_2_params(Z_OBJ(obj), ps_ce_graph, NULL, "withbackend", &r, &name, &opt);
		zval_ptr_dtor(&name); zval_ptr_dtor(&opt); zval_ptr_dtor(&obj);
		if (EG(exception)) RETURN_THROWS();
		RETURN_COPY_VALUE(&r);
	}
	RETURN_COPY_VALUE(&obj);
}

PHP_METHOD(Skein_Graph, findNonFinite)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *bindings, *options = NULL;
	zend_string *backend = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_ARRAY_HT(bindings) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(backend) Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	sk_backend_spec spec;
	char **opts; size_t nopts;
	if (!spec_of(backend, options, &spec, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	run_inputs ri;
	HashTable *withp = NULL;
	memset(&ri, 0, sizeof ri);
	if (!ps_bindings_with_parameters(g->g, bindings, true, &withp) || !run_inputs_make(withp ? withp : bindings, g->g, &ri)) { run_inputs_free(&ri); if (withp) zend_array_release(withp); ps_free_options(opts, nopts); RETURN_THROWS(); }
	sk_eager_options eo;
	memset(&eo, 0, sizeof eo);
	eo.struct_size = sizeof eo; eo.backend = &spec;
	char *json = NULL;
	sk_status st = sk_graph_find_nonfinite(g->g, ri.b, ri.n, &eo, &json);
	run_inputs_free(&ri);
	if (withp) zend_array_release(withp);
	ps_free_options(opts, nopts);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

PHP_METHOD(Skein_Graph, stats)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	char *json = NULL;

	zval *w;
	ZEND_PARSE_PARAMETERS_NONE();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	sk_graph *sg = graph_under(g, &w);
	if (!sg) RETURN_THROWS();
	sk_status st = sk_graph_stats(sg, &json);
	sk_graph_release(sg);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

PHP_METHOD(Skein_Graph, withBackend)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	zend_string *name;
	HashTable *options = NULL;
	sk_backend_spec spec;
	char **opts;
	size_t nopts;
	sk_graph *ng;
	zend_object *r;

	ZEND_PARSE_PARAMETERS_START(1, 2) Z_PARAM_STR(name) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(options) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	if (!ps_encode_options(options, &opts, &nopts)) { ps_free_options(opts, nopts); RETURN_THROWS(); }
	memset(&spec, 0, sizeof spec);
	spec.struct_size = sizeof spec;
	spec.backend = ZSTR_VAL(name);
	spec.options = (const char *const *)opts;
	spec.noptions = nopts;
	if (sk_graph_with_backend(g->g, &spec, &ng) != SK_OK) { ps_free_options(opts, nopts); ps_throw(); RETURN_THROWS(); }
	ps_free_options(opts, nopts);
	r = graph_derive(g, ng, true);
	if (graph_from(r)->backend) zend_string_release(graph_from(r)->backend);
	graph_from(r)->backend = zend_string_copy(name);
	if (graph_from(r)->options) zend_array_release(graph_from(r)->options);
	graph_from(r)->options = options && zend_hash_num_elements(options) ? zend_array_dup(options) : NULL;
	RETURN_OBJ(r);
}

/* a copy with metadata: what describes it (a model's numerics ...), shown by stats() and placement(); not part of its plans */
PHP_METHOD(Skein_Graph, withMetadata)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *ht;
	zend_string *k;
	zval *v;
	char **kv = NULL;
	size_t n = 0;
	sk_graph *ng;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(ht) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	kv = ecalloc(zend_hash_num_elements(ht) + 1, sizeof *kv);
	ZEND_HASH_FOREACH_STR_KEY_VAL(ht, k, v) {
		if (!k) { ps_free_options(kv, n); zend_argument_value_error(1, "must map names to values"); RETURN_THROWS(); }
		zend_string *sv = zval_get_string(v);
		kv[n] = emalloc(ZSTR_LEN(k) + ZSTR_LEN(sv) + 2);
		snprintf(kv[n], ZSTR_LEN(k) + ZSTR_LEN(sv) + 2, "%s=%s", ZSTR_VAL(k), ZSTR_VAL(sv));
		n++;
		zend_string_release(sv);
	} ZEND_HASH_FOREACH_END();
	sk_status st = sk_graph_with_metadata(g->g, (const char *const *)kv, n, &ng);
	ps_free_options(kv, n);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	RETURN_OBJ(graph_derive(g, ng, true));
}

/* one setting as "key=value" for sk_graph_config (prefix: "stage.<sel>." or ""); false after a thrown error */
static bool config_kv(const char *prefix, zend_string *k, zval *v, char ***kv, size_t *n)
{
	char buf[300];
	ZVAL_DEREF(v);
	if (Z_TYPE_P(v) == IS_NULL) snprintf(buf, sizeof buf, "%s%s=", prefix, ZSTR_VAL(k));
	else if (Z_TYPE_P(v) == IS_LONG) snprintf(buf, sizeof buf, "%s%s=" ZEND_LONG_FMT, prefix, ZSTR_VAL(k), Z_LVAL_P(v));
	else if (Z_TYPE_P(v) == IS_TRUE || Z_TYPE_P(v) == IS_FALSE) snprintf(buf, sizeof buf, "%s%s=%s", prefix, ZSTR_VAL(k), Z_TYPE_P(v) == IS_TRUE ? "true" : "false");
	else if (Z_TYPE_P(v) == IS_STRING) snprintf(buf, sizeof buf, "%s%s=%s", prefix, ZSTR_VAL(k), Z_STRVAL_P(v));
	else { zend_type_error("config(): '%s' is %s, not a setting's value (int, bool, string or null)", ZSTR_VAL(k), zend_zval_type_name(v)); return false; }
	*kv = erealloc(*kv, sizeof(char *) * (*n + 1));
	(*kv)[(*n)++] = estrdup(buf);
	return true;
}

/* the graph's shared settings, changed in place (array or Context); the resolved settings */
PHP_METHOD(Skein_Graph, config)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	zval *arg = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_ZVAL(arg) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	if (arg && Z_TYPE_P(arg) != IS_NULL) {
		HashTable *ht;
		char **kv = NULL;
		size_t n = 0;
		bool ok = true;
		if (Z_TYPE_P(arg) == IS_OBJECT && Z_OBJCE_P(arg) == ps_ce_context) {
			ht = ps_context_settings(Z_OBJ_P(arg));
			if (ps_context_has_spec(ht) || zend_hash_str_exists(ht, "waiter", 6)) { zend_value_error("config(): a Context's backend, options, devices, placement and waiter say where and how a graph runs, not its shared settings (Graph::withContext())"); RETURN_THROWS(); }
		} else if (Z_TYPE_P(arg) == IS_ARRAY) ht = Z_ARRVAL_P(arg);
		else { zend_argument_type_error(1, "must be an array, a Skein\\Context or null, %s given", zend_zval_type_name(arg)); RETURN_THROWS(); }
		zend_string *k;
		zval *v;
		ZEND_HASH_FOREACH_STR_KEY_VAL(ht, k, v) {
			if (!ok) break;
			if (!k) { zend_argument_value_error(1, "must map setting names to values"); ok = false; break; }
			if (zend_string_equals_literal(k, "stages")) {
				ZVAL_DEREF(v);
				if (Z_TYPE_P(v) == IS_NULL) continue;
				if (Z_TYPE_P(v) != IS_ARRAY) { zend_type_error("config(): 'stages' maps a stage (its index or its device) to its settings"); ok = false; break; }
				zend_string *sk; zend_ulong si; zval *sv;
				ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(v), si, sk, sv) {
					char pre[200];
					if (sk) snprintf(pre, sizeof pre, "stage.%s.", ZSTR_VAL(sk)); else snprintf(pre, sizeof pre, "stage." ZEND_ULONG_FMT ".", si);
					ZVAL_DEREF(sv);
					if (Z_TYPE_P(sv) != IS_ARRAY) { zend_type_error("config(): the settings of a stage are an array"); ok = false; break; }
					zend_string *k2; zval *v2;
					ZEND_HASH_FOREACH_STR_KEY_VAL(Z_ARRVAL_P(sv), k2, v2) {
						if (!k2 || !config_kv(pre, k2, v2, &kv, &n)) { if (!k2) zend_value_error("config(): the settings of a stage map names to values"); ok = false; break; }
					} ZEND_HASH_FOREACH_END();
					if (!ok) break;
				} ZEND_HASH_FOREACH_END();
				continue;
			}
			if (zend_string_equals_literal(k, "require_kernels")) { zend_value_error("config(): require_kernels is a setting of a graph's backend (withBackend(), withContext()), not a shared one"); ok = false; break; }
			if (!config_kv("", k, v, &kv, &n)) ok = false;
		} ZEND_HASH_FOREACH_END();
		if (ok) {
			if (sk_graph_config(g->g, (const char *const *)kv, n) != SK_OK) { ps_throw(); ok = false; }
			else if (g->derived) {   /* (the graphs derived for the default context's backend) */
				zval *d;
				ZEND_HASH_FOREACH_VAL(g->derived, d) { sk_graph_config((sk_graph *)Z_PTR_P(d), (const char *const *)kv, n); } ZEND_HASH_FOREACH_END();
			}
		}
		ps_free_options(kv, n);
		if (!ok) RETURN_THROWS();
	}
	char *json = NULL;
	if (sk_graph_config_json(g->g, &json) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

/* the graph under a context (its backend, options, devices, placement and policy; its waiter for this graph's runs) */
PHP_METHOD(Skein_Graph, withContext)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	zend_object *c;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_OBJ_OF_CLASS(c, ps_ce_context) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	HashTable *s = ps_context_settings(c);
	sk_graph *ng = ps_context_apply(g->g, s);
	if (!ng) RETURN_THROWS();
	zend_object *r = graph_derive(g, ng, true);
	zval *be = zend_hash_str_find(s, "backend", 7), *opts = zend_hash_str_find(s, "options", 7), *w = zend_hash_str_find(s, "waiter", 6);
	if (be) { if (graph_from(r)->backend) zend_string_release(graph_from(r)->backend); graph_from(r)->backend = zend_string_copy(Z_STR_P(be)); }
	if (opts) { if (graph_from(r)->options) zend_array_release(graph_from(r)->options); graph_from(r)->options = zend_array_dup(Z_ARRVAL_P(opts)); }
	zval_ptr_dtor(&graph_from(r)->waiter);
	if (w) ZVAL_COPY(&graph_from(r)->waiter, w); else if (Z_TYPE(g->waiter) != IS_UNDEF) ZVAL_COPY(&graph_from(r)->waiter, &g->waiter);
	RETURN_OBJ(r);
}

/* g attached to a project (a derived Graph): its runs take leases there (Skein\Project) */
zend_object *ps_graph_with_project(zend_object *go, zend_object *project, const char *name, int rank)
{
	ps_graph *g = graph_from(go);
	sk_graph *ng = NULL;
	if (!g->g) { zend_throw_error(NULL, "Skein\\Graph is not constructed"); return NULL; }
	if (sk_project_attach(ps_project_handle(project), g->g, name, rank, &ng) != SK_OK) { ps_throw(); return NULL; }
	return graph_derive(g, ng, true);
}

PHP_METHOD(Skein_Graph, withProject)
{
	zend_object *p;
	zend_string *name = NULL, *rank = NULL;
	ZEND_PARSE_PARAMETERS_START(1, 3) Z_PARAM_OBJ_OF_CLASS(p, ps_ce_project) Z_PARAM_OPTIONAL Z_PARAM_STR_OR_NULL(name) Z_PARAM_STR(rank) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	int r = rank ? ps_rank_of(rank) : SK_RANK_NORMAL;
	if (r < 0) RETURN_THROWS();
	zend_object *ng = ps_graph_with_project(Z_OBJ_P(ZEND_THIS), p, name ? ZSTR_VAL(name) : NULL, r);
	if (!ng) RETURN_THROWS();
	RETURN_OBJ(ng);
}

/* the memory of the graph's last run per device, by kind (sk_graph_memory) */
PHP_METHOD(Skein_Graph, memory)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	char *json = NULL;
	zval *w;
	ZEND_PARSE_PARAMETERS_NONE();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	sk_graph *sg = graph_under(g, &w);
	if (!sg) RETURN_THROWS();
	sk_status st = sk_graph_memory(sg, &json);
	sk_graph_release(sg);
	if (st != SK_OK) { ps_throw(); RETURN_THROWS(); }
	php_json_decode_ex(return_value, json, strlen(json), PHP_JSON_OBJECT_AS_ARRAY, 64);
	sk_free_string(json);
}

/* where the weights of the graph's compiled plans are: 'host', 'drop', 'device' (sk_graph_reside), for the graph and its runs under contexts */
PHP_METHOD(Skein_Graph, reside)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	zend_string *where;
	int w;
	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_STR(where) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	if (zend_string_equals_literal(where, "device")) w = SK_RESIDE_DEVICE;
	else if (zend_string_equals_literal(where, "host")) w = SK_RESIDE_HOST;
	else if (zend_string_equals_literal(where, "drop")) w = SK_RESIDE_DROP;
	else if (zend_string_equals_literal(where, "spill")) w = SK_RESIDE_SPILL;
	else { zend_argument_value_error(1, "must be 'device', 'host', 'drop' or 'spill', not '%s'", ZSTR_VAL(where)); RETURN_THROWS(); }
	if (sk_graph_reside(g->g, w) != SK_OK) { ps_throw(); RETURN_THROWS(); }
	if (g->derived) {
		zval *d;
		ZEND_HASH_FOREACH_VAL(g->derived, d) { if (sk_graph_reside((sk_graph *)Z_PTR_P(d), w) != SK_OK) { ps_throw(); RETURN_THROWS(); } } ZEND_HASH_FOREACH_END();
	}
}

PHP_METHOD(Skein_Graph, withDimensions)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	HashTable *bounds;
	zend_string *k;
	zval *v;
	zend_ulong h;
	sk_dim_bound *b;
	uint32_t n = 0;
	sk_graph *ng;
	zend_object *r;

	ZEND_PARSE_PARAMETERS_START(1, 1) Z_PARAM_ARRAY_HT(bounds) ZEND_PARSE_PARAMETERS_END();
	if (!graph_of(ZEND_THIS)) RETURN_THROWS();
	b = ecalloc(zend_hash_num_elements(bounds) + 1, sizeof *b);
	ZEND_HASH_FOREACH_KEY_VAL(bounds, h, k, v) {
		(void)h;
		if (!k) { zend_argument_value_error(1, "must be indexed by the names of symbolic dimensions"); efree(b); RETURN_THROWS(); }
		b[n].name = ZSTR_VAL(k);
		ZVAL_DEREF(v);
		if (Z_TYPE_P(v) == IS_LONG) { b[n].min = 1; b[n].typical = b[n].max = Z_LVAL_P(v); if (Z_LVAL_P(v) < 1) b[n].min = 2; }
		else if (Z_TYPE_P(v) == IS_ARRAY && zend_hash_num_elements(Z_ARRVAL_P(v)) == 3) {
			int64_t lim[3];
			int i = 0;
			zval *e;
			bool ok = true;

			ZEND_HASH_FOREACH_VAL(Z_ARRVAL_P(v), e) { if (Z_TYPE_P(e) != IS_LONG) ok = false; else lim[i] = Z_LVAL_P(e); i++; } ZEND_HASH_FOREACH_END();
			if (ok) { b[n].min = lim[0]; b[n].typical = lim[1]; b[n].max = lim[2]; }
			else { b[n].min = 1; b[n].typical = 0; b[n].max = 0; }
		} else { b[n].min = 1; b[n].typical = 0; b[n].max = 0; }   /* invalid: libskein says so (after checking the name) */
		n++;
	} ZEND_HASH_FOREACH_END();
	if (sk_graph_with_dimensions(g->g, b, n, &ng) != SK_OK) { efree(b); ps_throw(); RETURN_THROWS(); }
	r = graph_derive(g, ng, true);
	for (uint32_t i = 0; i < n; i++) {
		zval arr;

		array_init(&arr);
		add_next_index_long(&arr, b[i].min);
		add_next_index_long(&arr, b[i].typical);
		add_next_index_long(&arr, b[i].max);
		zend_hash_str_update(&graph_from(r)->dims, b[i].name, strlen(b[i].name), &arr);
	}
	efree(b);
	RETURN_OBJ(r);
}

static ZEND_NAMED_FUNCTION(hook_inputs) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_ARR(zend_array_dup(&graph_from(Z_OBJ_P(ZEND_THIS))->ins)); }
static ZEND_NAMED_FUNCTION(hook_parameters) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_ARR(zend_array_dup(&graph_from(Z_OBJ_P(ZEND_THIS))->params)); }
static ZEND_NAMED_FUNCTION(hook_outputs) { ZEND_PARSE_PARAMETERS_NONE(); RETURN_ARR(zend_array_dup(&graph_from(Z_OBJ_P(ZEND_THIS))->outs)); }

static ZEND_NAMED_FUNCTION(hook_dimensions)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	zend_string *k;
	zval *v;

	ZEND_PARSE_PARAMETERS_NONE();
	array_init(return_value);
	ZEND_HASH_FOREACH_STR_KEY_VAL(&g->dims, k, v) {
		zval e, t;

		array_init(&e);
		ZVAL_COPY(&t, zend_hash_index_find(Z_ARRVAL_P(v), 0)); add_assoc_zval(&e, "min", &t);
		ZVAL_COPY(&t, zend_hash_index_find(Z_ARRVAL_P(v), 1)); add_assoc_zval(&e, "opt", &t);
		ZVAL_COPY(&t, zend_hash_index_find(Z_ARRVAL_P(v), 2)); add_assoc_zval(&e, "max", &t);
		add_assoc_zval_ex(return_value, ZSTR_VAL(k), ZSTR_LEN(k), &e);
	} ZEND_HASH_FOREACH_END();
}

ZEND_BEGIN_ARG_WITH_RETURN_TYPE_INFO_EX(ai_graph_hook_array, 0, 0, IS_ARRAY, 0)
ZEND_END_ARG_INFO()

/* a Graph object over a libskein graph (taken): outputs and inputs as libskein names them */
zend_object *ps_graph_wrap(sk_graph *sg)
{
	zval obj;
	ps_graph *n;
	const sk_named_expr *outs;
	size_t nout;

	object_init_ex(&obj, ps_ce_graph);
	n = graph_from(Z_OBJ(obj));
	n->g = sg;
	sk_graph_outputs(sg, &outs, &nout);
	for (size_t i = 0; i < nout; i++) {
		zval z;
		ps_expr_to_zval(outs[i].expr, &z);
		zend_symtable_str_update(&n->outs, outs[i].name, strlen(outs[i].name), &z);
	}
	graph_fill_inputs(n);
	return Z_OBJ(obj);
}

/* the libskein graph of a Graph object (for the other parts of the binding: onnx save) */
sk_graph *ps_graph_handle(zend_object *o) { return o && o->ce == ps_ce_graph ? graph_from(o)->g : NULL; }

void ps_graph_minit(void)
{
	zend_class_entry ce;
	const buffers_virtual_prop props[] = {
		{ "inputs", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_inputs, ai_graph_hook_array },
		{ "outputs", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_outputs, ai_graph_hook_array },
		{ "dimensions", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_dimensions, ai_graph_hook_array },
		{ "parameters", (zend_type) ZEND_TYPE_INIT_MASK(MAY_BE_ARRAY), hook_parameters, ai_graph_hook_array },
	};

	memcpy(&graph_handlers, &std_object_handlers, sizeof graph_handlers);
	graph_handlers.offset = XtOffsetOf(ps_graph, std);
	graph_handlers.free_obj = graph_free;
	graph_handlers.clone_obj = NULL;
	INIT_CLASS_ENTRY(ce, "Skein\\Graph", class_Skein_Graph_methods);
	ps_ce_graph = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_graph->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_graph->create_object = graph_create;
	buffers_declare_virtual_props(ps_ce_graph, props, 4);
}
