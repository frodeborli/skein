// SPDX-License-Identifier: MIT OR Apache-2.0
/* Skein\Graph (a recipe: its outputs, inputs and dimensions; Skein\Project runs it), and running recipes for projects. */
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
	sk_graph *g;                         /* with its dimensions applied */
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
	return &g->std;
}

static void graph_free(zend_object *o)
{
	ps_graph *g = graph_from(o);

	zend_hash_destroy(&g->outs);
	zend_hash_destroy(&g->ins);
	zend_hash_destroy(&g->params);
	zend_hash_destroy(&g->dims);
	if (g->g) sk_graph_release(g->g);
	zend_object_std_dtor(o);
}

static zend_string *out_name(zend_ulong h, zend_string *k) { return k ? zend_string_copy(k) : zend_long_to_str((zend_long)h); }
static zval *find_output(ps_graph *g, zend_string *name);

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
	bool scalars = false;   /* (ternary round 6) only when a binding is a bool, an int or a float: the inputs looked up by name otherwise cost 18 us a call of the 27B's 131 */
	if (values && bindings) {
		zval *bv;
		ZEND_HASH_FOREACH_VAL(bindings, bv) {
			ZVAL_DEREF(bv);
			if (Z_TYPE_P(bv) == IS_TRUE || Z_TYPE_P(bv) == IS_FALSE || Z_TYPE_P(bv) == IS_LONG || Z_TYPE_P(bv) == IS_DOUBLE) { scalars = true; break; }
		} ZEND_HASH_FOREACH_END();
	}
	if (scalars) for (size_t i = 0; i < n; i++) {   /* a hole given a bool, an int or a float: a 0-d Tensor of its declared dtype (else Bool, Int64, Float32) */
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
			ri->b[i].value.kind = SK_OPERAND_TENSOR;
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
			ri->b[i].value.kind = SK_OPERAND_INT;   /* not an input: reported as unknown */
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

typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM]; } host_copy_t;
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

/* sk_run(g) with o's outputs and destinations, asynchronous as the setup says (a fiber with a waiter: it waits there), and waits for it; false
 * after throwing (*job: release it in any case) */
static bool run_wait(sk_graph *g, const sk_binding *b, size_t n, sk_run_options *o, sk_job **job)
{
	sk_job_state state;
	zval *waiter;

	o->async_min_ns = ps_waiter() && EG(active_fiber) ? -1 : INT64_MAX;   /* (-1: the graph's option async_min_ns, else libskein's default) */
	if (o->async_min_ns == -1 && ps_gather_set()) o->flags |= SK_RUN_GATHER;   /* (round 97: setup_async()'s gather closure) */
	if (PSG(defer_runs)) { o->async_min_ns = INT64_MAX; o->flags |= SK_RUN_DEFER; }   /* (round 96: queued at once, in a fiber too; the value read later, Skein\ready()) */
	if (sk_run(g, b, n, o, job) != SK_OK) { ps_throw(); return false; }
	if (!ps_job_gather(*job)) return false;
	if (sk_job_poll(*job, &state) != SK_OK && state != SK_JOB_RUNNING) { ps_throw(); return false; }
	if (state == SK_JOB_RUNNING) {
		waiter = ps_waiter();
		if (waiter && !ps_job_wait_with(*job, waiter)) return false;
		if (sk_job_wait(*job, -1, &state) != SK_OK) { ps_throw(); return false; }
	}
	return true;
}

/* Runs graph g for the requested outputs (names[nreq]); values[i] is what the caller sees as output i (an Expression or a Tensor, for
 * aliasing: an output that is a Tensor, or an Input, is returned as that very object). into: destinations (computeInto) or NULL.
 * single: return the one result instead of a list. */
/* (residency) the tensors a finished run was bound to (inputs, and destinations) that libskein asks to make resident on a device: each is made so, on this thread */
static bool residency_promote(const DLManagedTensorVersioned **ts, zend_object **os, size_t n)
{
	if (!n) return false;
	sk_residency *ds = emalloc(n * sizeof *ds);
	const bool made = sk_residency_take(ps_ctx(), ts, n, ds) && ps_tensors_promote(os, ds, n) > 0;
	efree(ds);
	return made;   /* (a tensor made resident has a new buffer: its host buffer may be gone) */
}

static void run_graph_once(sk_graph *g, HashTable *bindings, const char **names, zval *values, uint32_t nreq, zend_object **into, bool single, zval *return_value)
{
	run_inputs ri;
	sk_run_options o;
	sk_job *job = NULL;
	ps_dl *dst = NULL;
	DLManagedTensorVersioned **dstp = NULL, **res = NULL;

	HashTable *withp = NULL;
	memset(&ri, 0, sizeof ri);
	if (!ps_bindings_with_parameters(g, bindings, true, &withp)) goto out;
	if (withp) bindings = withp;
	if (!run_inputs_make(bindings, g, &ri)) goto out;
	if (!ps_upload_dirty()) goto out;   /* (PHP's writes to device results an expression captured: there before the run reads them) */
	memset(&o, 0, sizeof o);
	o.struct_size = sizeof o;
	o.outputs = names;
	o.noutputs = nreq;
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
	if (!run_wait(g, ri.b, ri.n, &o, &job)) goto out;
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
	if (dst) for (uint32_t i = 0; i < nreq; i++) ps_tensor_written(into[i]);   /* (the run wrote them: a host copy PHP read before is stale; after a failure too) */
	if (bindings) {   /* (and the inputs it may have updated in place: a state, a training step's parameters and moments; a copy PHP made clean is read again) */
		zval *bv;
		ZEND_HASH_FOREACH_VAL(bindings, bv) {
			ZVAL_DEREF(bv);
			if (Z_TYPE_P(bv) == IS_OBJECT && buffers_is_tensor(Z_OBJ_P(bv))) ps_tensor_written(Z_OBJ_P(bv));
		} ZEND_HASH_FOREACH_END();
	}
	if (job && !EG(exception)) {   /* (residency: the run is done, or queued with every host tensor it read copied to the device first (the backend defers no run that reads host memory in place): its tensors the caller's again) */
		const size_t cap = (bindings ? zend_hash_num_elements(bindings) : 0) + nreq;   /* (every tensor of a model's step: hundreds) */
		const DLManagedTensorVersioned **ts = emalloc((cap + 1) * sizeof *ts);
		zend_object **os = emalloc((cap + 1) * sizeof *os);
		size_t n = 0;
		uint32_t i = 0;
		zval *bv;

		if (bindings) ZEND_HASH_FOREACH_VAL(bindings, bv) {
			ZVAL_DEREF(bv);
			if (i < ri.n && n < cap && ri.b[i].value.kind == SK_OPERAND_TENSOR) { ts[n] = ri.b[i].value.u.tensor; os[n++] = Z_OBJ_P(bv); }
			i++;
		} ZEND_HASH_FOREACH_END();
		if (dst) for (i = 0; i < nreq && n < cap; i++) if (into[i]) { ts[n] = &dst[i].m; os[n++] = into[i]; }
		residency_promote(ts, os, n);
		efree(ts); efree(os);
	}
	run_inputs_free(&ri);
	if (withp) zend_array_release(withp);
	if (dst) efree(dst);
	if (dstp) efree(dstp);
}

extern zend_class_entry *ps_ce_does_not_fit;
/* A run that does not fit its device (its compile ran out of memory, on this thread or libskein's compile thread: a fiber's) is made again once if tensors made
 * resident on the device were asked back meanwhile (project_make_room marked them; they go back to the host here, on this thread) */
static void run_graph(sk_graph *g, HashTable *bindings, const char **names, zval *values, uint32_t nreq, zend_object **into, bool single, zval *return_value)
{
	run_graph_once(g, bindings, names, values, nreq, into, single, return_value);
	if (EG(exception) && instanceof_function(EG(exception)->ce, ps_ce_does_not_fit) && ps_residency_giveback()) {
		zend_clear_exception();
		run_graph_once(g, bindings, names, values, nreq, into, single, return_value);
	}
}

/* ---- recipes run by a project (Skein\Project: compute(), computeInto(); Graph::compute() and Expression::compute() are the default project's) ---- */

/* the recipe's graph, a new reference; NULL after throwing. A Graph's own; an Expression's is kept per recipe for the request (at most 1024), so
 * that the calls of fibers computing one recipe (this Expression, or one built alike on the same Parameters and tensors) are one recipe to a
 * project: they share its plan and its queue and coalesce as a Graph's calls do (round 58) */
sk_graph *ps_recipe_graph(zend_object *o)
{
	if (o->ce == ps_ce_graph) {
		ps_graph *g = graph_from(o);
		if (!g->g) { zend_throw_error(NULL, "This Graph was not constructed"); return NULL; }
		sk_graph_retain(g->g);
		return g->g;
	}
	ps_expr *x = ps_expr_from(o);
	if (!x->e) { zend_throw_error(NULL, "This Expression was not built"); return NULL; }
	if (!x->rkey) x->rkey = ps_recipe_key(x->e);
	sk_graph *sg = zend_hash_find_ptr(&PSG(expr_graphs), x->rkey);
	if (sg) { sk_graph_retain(sg); return sg; }
	sk_named_expr out = { "result", x->e };
	if (sk_graph_create(ps_ctx(), &out, 1, NULL, 0, &sg) != SK_OK) { ps_throw(); return NULL; }
	if (zend_hash_num_elements(&PSG(expr_graphs)) >= 1024) zend_hash_clean(&PSG(expr_graphs));   /* (a bound: recipes made anew each time) */
	sk_graph_retain(sg);
	zend_hash_update_ptr(&PSG(expr_graphs), x->rkey, sg);
	return sg;
}

/* runs rt, the graph of recipe o: a Graph's outputs (names: those, else all), into (an array name => Tensor) when given; an Expression's value
 * (into: a Tensor) */
/* (compiler round 4, item 0) Project::compile(): the inputs bound as a run binds them (parameters' defaults, tensors as DLPack), the plan compiled
 * (sk_graph_compile), nothing run. false after throwing */
bool ps_compile_recipe(sk_graph *g, HashTable *bindings, const char *const *names, uint32_t n)
{
	run_inputs ri;
	HashTable *withp = NULL;
	bool ok = false;
	memset(&ri, 0, sizeof ri);
	if (!ps_bindings_with_parameters(g, bindings, true, &withp)) goto out;
	if (!run_inputs_make(withp ? withp : bindings, g, &ri)) goto out;
	if (sk_graph_compile(g, ri.b, ri.n, names, n) != SK_OK) { ps_throw(); goto out; }
	ok = true;
out:
	run_inputs_free(&ri);
	if (withp) zend_array_release(withp);
	return ok;
}

/* ---- Skein\Compiling (compiler 4, item ii): Project::compileInBackground(), a compile on libskein's compile thread (sk_graph_compile_async) ----
 * It holds the inputs (borrowed by the job until it ends: their shapes; values are not read) and the job. */
zend_class_entry *ps_ce_compiling;
static zend_object_handlers compiling_handlers;

typedef struct {
	sk_job *job;
	run_inputs ri;
	HashTable *bindings;                 /* held: the inputs as the compile sees them */
	uint32_t ninto;                      /* (compiler 4, readyInBackground()) the destinations, held, and their DLPack views */
	zend_object **into;
	ps_dl *dl;
	DLManagedTensorVersioned **dlp;
	zend_object std;
} ps_compiling;

static ps_compiling *compiling_from(zend_object *o) { return (ps_compiling *)((char *)o - XtOffsetOf(ps_compiling, std)); }

static zend_object *compiling_create(zend_class_entry *ce)
{
	ps_compiling *c = zend_object_alloc(sizeof(ps_compiling), ce);
	zend_object_std_init(&c->std, ce);
	c->std.handlers = &compiling_handlers;
	return &c->std;
}

static void compiling_free(zend_object *o)
{
	ps_compiling *c = compiling_from(o);
	if (c->job) { sk_job_cancel(c->job); sk_job_release(c->job); }   /* (not begun: dropped; begun: its end waited for) */
	for (uint32_t i = 0; i < c->ninto; i++) if (c->into[i]) OBJ_RELEASE(c->into[i]);
	if (c->into) efree(c->into);
	if (c->dl) efree(c->dl);
	if (c->dlp) efree(c->dlp);
	run_inputs_free(&c->ri);
	if (c->bindings) zend_array_release(c->bindings);
	zend_object_std_dtor(o);
}

/* Project::compileInBackground(): the inputs bound as a run binds them, the compile queued; false after throwing */
bool ps_compiling_new(sk_graph *g, HashTable *bindings, const char *const *names, uint32_t n, zval *return_value)
{
	zend_object *o = compiling_create(ps_ce_compiling);
	ps_compiling *c = compiling_from(o);
	ZVAL_OBJ(return_value, o);
	HashTable *withp = NULL;
	if (!ps_bindings_with_parameters(g, bindings, true, &withp)) goto fail;
	c->bindings = withp ? withp : zend_array_dup(bindings);
	if (!run_inputs_make(c->bindings, g, &c->ri)) goto fail;
	if (sk_graph_compile_async(g, c->ri.b, c->ri.n, names, n, &c->job) != SK_OK) { c->job = NULL; ps_throw(); goto fail; }
	return true;
fail:
	zval_ptr_dtor(return_value);
	ZVAL_UNDEF(return_value);
	return false;
}

/* (compiler 4) Project::readyInBackground(): as ps_compiling_new(), the destinations held and given as the runs' (sk_graph_ready_async) */
bool ps_ready_new(sk_graph *g, HashTable *bindings, const char *const *names, zend_object *const *into, uint32_t n, bool runs, zval *return_value)
{
	zend_object *o = compiling_create(ps_ce_compiling);
	ps_compiling *c = compiling_from(o);
	ZVAL_OBJ(return_value, o);
	HashTable *withp = NULL;
	if (!ps_bindings_with_parameters(g, bindings, true, &withp)) goto fail;
	c->bindings = withp ? withp : zend_array_dup(bindings);
	if (!run_inputs_make(c->bindings, g, &c->ri)) goto fail;
	c->into = ecalloc(n ? n : 1, sizeof(zend_object *));
	c->dl = ecalloc(n ? n : 1, sizeof(ps_dl));
	c->dlp = ecalloc(n ? n : 1, sizeof(DLManagedTensorVersioned *));
	for (uint32_t i = 0; i < n; i++) {
		GC_ADDREF(into[i]);
		c->into[i] = into[i];
		c->ninto = i + 1;
		if (!ps_tensor_dlpack(into[i], &c->dl[i])) goto fail;
		c->dlp[i] = &c->dl[i].m;
	}
	sk_run_options ro;
	memset(&ro, 0, sizeof ro);
	ro.struct_size = sizeof ro;
	ro.outputs = names; ro.noutputs = n;
	ro.into = c->dlp; ro.ninto = n;
	ro.flags = runs ? 0 : SK_READY_PLAN_ONLY;
	if (sk_graph_ready_async(g, c->ri.b, c->ri.n, &ro, &c->job) != SK_OK) { c->job = NULL; ps_throw(); goto fail; }
	return true;
fail:
	zval_ptr_dtor(return_value);
	ZVAL_UNDEF(return_value);
	return false;
}

/* whether it has ended: true, or the compile's error thrown; false while it runs */
static bool compiling_poll(ps_compiling *c, bool *ended)
{
	sk_job_state state;
	*ended = false;
	if (!c->job) { zend_throw_error(NULL, "This Skein\\Compiling was not made by Project::compileInBackground()"); return false; }
	if (sk_job_poll(c->job, &state) != SK_OK && state != SK_JOB_RUNNING) { ps_throw(); return false; }
	*ended = state != SK_JOB_RUNNING;
	return true;
}

PHP_METHOD(Skein_Compiling, __construct)
{
	zend_throw_error(NULL, "A Skein\\Compiling is made by Skein\\Project::compileInBackground()");
}

PHP_METHOD(Skein_Compiling, done)
{
	ZEND_PARSE_PARAMETERS_NONE();
	bool ended;
	if (!compiling_poll(compiling_from(Z_OBJ_P(ZEND_THIS)), &ended)) RETURN_THROWS();
	RETURN_BOOL(ended);
}

PHP_METHOD(Skein_Compiling, wait)
{
	ZEND_PARSE_PARAMETERS_NONE();
	ps_compiling *c = compiling_from(Z_OBJ_P(ZEND_THIS));
	bool ended;
	if (!compiling_poll(c, &ended)) RETURN_THROWS();
	if (!ended) {
		zval *waiter = ps_waiter();
		sk_job_state state;
		if (waiter && EG(active_fiber)) { if (!ps_job_wait_with(c->job, waiter)) RETURN_THROWS(); }
		else if (sk_job_wait(c->job, -1, &state) != SK_OK && state != SK_JOB_RUNNING) { ps_throw(); RETURN_THROWS(); }
		if (!compiling_poll(c, &ended)) RETURN_THROWS();
	}
}

PHP_METHOD(Skein_Compiling, cancel)
{
	ZEND_PARSE_PARAMETERS_NONE();
	ps_compiling *c = compiling_from(Z_OBJ_P(ZEND_THIS));
	if (c->job) sk_job_cancel(c->job);
}

void ps_run_recipe(zend_object *o, sk_graph *rt, HashTable *bindings, zval *names, int nnames, zval *into, zval *return_value)
{
	zval unused;
	ZVAL_UNDEF(&unused);
	if (o->ce != ps_ce_graph) {
		const char *rn[1] = { "result" };
		zval val;
		zend_object *dst = into ? Z_OBJ_P(into) : NULL;
		ZVAL_OBJ(&val, o);
		run_graph(rt, bindings, rn, &val, 1, dst ? &dst : NULL, true, into ? &unused : return_value);
		zval_ptr_dtor(&unused);
		return;
	}
	ps_graph *g = graph_from(o);
	uint32_t nreq, i = 0;
	zend_string *k;
	zend_ulong h;
	zval *z;
	nreq = into ? zend_hash_num_elements(Z_ARRVAL_P(into)) : nnames ? (uint32_t)nnames : zend_hash_num_elements(&g->outs);
	if (into && !nreq) return;
	const char **req = ecalloc(nreq ? nreq : 1, sizeof(char *));
	zend_string **reqs = ecalloc(nreq ? nreq : 1, sizeof(zend_string *));
	zval *values = ecalloc(nreq ? nreq : 1, sizeof(zval));
	zend_object **dst = into ? ecalloc(nreq, sizeof(zend_object *)) : NULL;
	if (into) {
		ZEND_HASH_FOREACH_KEY_VAL(Z_ARRVAL_P(into), h, k, z) {
			ZVAL_DEREF(z);
			if (Z_TYPE_P(z) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(z))) { zend_type_error("computeInto(): a Graph's outputs map output names to Buffers\\Tensor objects, %s given", zend_zval_type_name(z)); goto out; }
			reqs[i] = out_name(h, k);
			zval *found = find_output(g, reqs[i]);
			if (!found) { zend_value_error("Unknown output '%s'", ZSTR_VAL(reqs[i])); i++; goto out; }
			req[i] = ZSTR_VAL(reqs[i]);
			ZVAL_COPY_VALUE(&values[i], found);
			dst[i] = Z_OBJ_P(z);
			i++;
		} ZEND_HASH_FOREACH_END();
	} else if (nnames) {
		for (int q = 0; q < nnames; q++) {
			if (Z_TYPE(names[q]) != IS_STRING) { zend_type_error("An output name must be of type string, %s given", zend_zval_type_name(&names[q])); goto out; }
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
	run_graph(rt, bindings, req, values, nreq, dst, false, into ? &unused : return_value);
	zval_ptr_dtor(&unused);
out:
	for (uint32_t q = 0; q < i; q++) zend_string_release(reqs[q]);
	efree(req); efree(reqs); efree(values);
	if (dst) efree(dst);
}

/* ---- Skein\Call (ternary round 9): a computeInto() made once (Project::prepare()), run again with only what changes ----
 * It keeps what each computeInto() made again: the bindings and the destinations as DLPack tensors (exported once), the outputs' names, the
 * buffers a run writes. A run checks each buffer once (ready, a host copy PHP wrote uploaded, still at its address: else everything is exported
 * again), not each tensor's layout. */
zend_class_entry *ps_ce_call;
static zend_object_handlers call_handlers;

typedef struct {
	zend_object *project, *recipe;       /* held */
	HashTable *bindings;                 /* held: name => Tensor, as the run sees them (Inputs' defaults, scalars as tensors) */
	HashTable *into;                     /* held: output name => Tensor */
	run_inputs ri;                       /* the bindings exported (ri.names: their names) */
	uint32_t nreq;
	zend_string **reqs;                  /* the outputs asked for */
	const char **req;
	zend_object **dst;                   /* borrowed from into */
	ps_dl *dl;
	DLManagedTensorVersioned **dlp;
	zend_object **bufs;                  /* the distinct buffers of the bindings and destinations (borrowed: the tensors hold them) */
	const uint8_t **bases;               /* where each was when exported */
	uint32_t nbufs;
	bool stale;                          /* export again before the next run */
	zend_object std;
} ps_call;

static ps_call *call_from(zend_object *o) { return (ps_call *)((char *)o - XtOffsetOf(ps_call, std)); }

static zend_object *call_create(zend_class_entry *ce)
{
	ps_call *c = zend_object_alloc(sizeof(ps_call), ce);

	zend_object_std_init(&c->std, ce);
	c->std.handlers = &call_handlers;
	return &c->std;
}

static void call_unexport(ps_call *c)
{
	run_inputs_free(&c->ri);
	memset(&c->ri, 0, sizeof c->ri);
	if (c->bufs) efree(c->bufs);
	if (c->bases) efree(c->bases);
	c->bufs = NULL; c->bases = NULL; c->nbufs = 0;
}

static void call_free(zend_object *o)
{
	ps_call *c = call_from(o);

	call_unexport(c);
	for (uint32_t i = 0; c->reqs && i < c->nreq; i++) zend_string_release(c->reqs[i]);
	if (c->reqs) efree(c->reqs);
	if (c->req) efree(c->req);
	if (c->dst) efree(c->dst);
	if (c->dl) efree(c->dl);
	if (c->dlp) efree(c->dlp);
	if (c->bindings) zend_array_release(c->bindings);
	if (c->into) zend_array_release(c->into);
	if (c->recipe) OBJ_RELEASE(c->recipe);
	if (c->project) OBJ_RELEASE(c->project);
	zend_object_std_dtor(o);
}

static bool call_add_buffer(ps_call *c, zend_object *tensor)
{
	buffers_tensor_info ti;
	buffers_buffer_info bi;

	memset(&bi, 0, sizeof bi);
	if (buffers_tensor_get_info(tensor, &ti) == FAILURE || buffers_buffer_get_info(ti.buffer, &bi) == FAILURE) return false;
	for (uint32_t i = 0; i < c->nbufs; i++) if (c->bufs[i] == ti.buffer) return true;
	c->bufs[c->nbufs] = ti.buffer;
	c->bases[c->nbufs++] = bi.base;
	return true;
}

/* the bindings and destinations as DLPack tensors, and their buffers; false after throwing */
static bool call_export(ps_call *c, sk_graph *rt)
{
	call_unexport(c);
	if (!run_inputs_make(c->bindings, rt, &c->ri)) return false;
	c->bufs = ecalloc(c->ri.n + c->nreq + 1, sizeof(zend_object *));
	c->bases = ecalloc(c->ri.n + c->nreq + 1, sizeof(uint8_t *));
	uint32_t i = 0;
	zval *v;
	ZEND_HASH_FOREACH_VAL(c->bindings, v) {
		ZVAL_DEREF(v);
		if (c->ri.b[i++].value.kind == SK_OPERAND_TENSOR && !call_add_buffer(c, Z_OBJ_P(v))) return false;
	} ZEND_HASH_FOREACH_END();
	for (i = 0; i < c->nreq; i++) {
		if (!ps_tensor_dlpack(c->dst[i], &c->dl[i]) || !call_add_buffer(c, c->dst[i])) return false;
		c->dlp[i] = &c->dl[i].m;
	}
	c->stale = false;
	return true;
}

/* Project::prepare(): the call of graph recipe with destinations into and inputs, checked by a first export (a run checks the rest) */
void ps_call_new(zend_object *project, zend_object *recipe, HashTable *into, HashTable *inputs, zval *return_value)
{
	ps_graph *g = graph_from(recipe);
	zend_string *k;
	zend_ulong h;
	zval *z;
	uint32_t i = 0;

	if (!g->g) { zend_throw_error(NULL, "This Graph was not constructed"); return; }
	if (!zend_hash_num_elements(into)) { zend_argument_value_error(2, "names at least one output (output name => Buffers\\Tensor)"); return; }
	zend_object *o = call_create(ps_ce_call);
	ps_call *c = call_from(o);
	ZVAL_OBJ(return_value, o);
	c->project = project; GC_ADDREF(project);
	c->recipe = recipe; GC_ADDREF(recipe);
	c->into = zend_array_dup(into);
	c->nreq = zend_hash_num_elements(c->into);
	c->reqs = ecalloc(c->nreq, sizeof(zend_string *));
	c->req = ecalloc(c->nreq, sizeof(char *));
	c->dst = ecalloc(c->nreq, sizeof(zend_object *));
	c->dl = ecalloc(c->nreq, sizeof(ps_dl));
	c->dlp = ecalloc(c->nreq, sizeof(DLManagedTensorVersioned *));
	ZEND_HASH_FOREACH_KEY_VAL(c->into, h, k, z) {
		ZVAL_DEREF(z);
		c->reqs[i] = out_name(h, k);
		c->req[i] = ZSTR_VAL(c->reqs[i]);
		if (Z_TYPE_P(z) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(z))) { i++; zend_type_error("prepare(): a Graph's outputs map output names to Buffers\\Tensor objects, %s given", zend_zval_type_name(z)); goto fail; }
		if (!find_output(g, c->reqs[i])) { zend_value_error("Unknown output '%s'", c->req[i]); i++; goto fail; }
		c->dst[i++] = Z_OBJ_P(z);
	} ZEND_HASH_FOREACH_END();
	sk_graph *rt = ps_project_runtime(project, recipe);
	if (!rt) goto fail;
	HashTable *withp = NULL;
	bool ok = ps_bindings_with_parameters(rt, inputs, true, &withp);
	if (ok) c->bindings = withp ? withp : zend_array_dup(inputs);
	ok = ok && call_export(c, rt);
	sk_graph_release(rt);
	if (ok) return;
fail:
	c->nreq = i;   /* (the names made so far) */
	zval_ptr_dtor(return_value);
	ZVAL_UNDEF(return_value);
}

PHP_METHOD(Skein_Call, __construct)
{
	zend_throw_error(NULL, "A Skein\\Call is made by Skein\\Project::prepare()");
}

PHP_METHOD(Skein_Call, run)
{
	HashTable *inputs = NULL;
	ZEND_PARSE_PARAMETERS_START(0, 1) Z_PARAM_OPTIONAL Z_PARAM_ARRAY_HT(inputs) ZEND_PARSE_PARAMETERS_END();
	ps_call *c = call_from(Z_OBJ_P(ZEND_THIS));
	if (!c->bindings) { zend_throw_error(NULL, "This Skein\\Call was not prepared"); RETURN_THROWS(); }
	sk_graph *rt = ps_project_runtime(c->project, c->recipe);
	if (!rt) RETURN_THROWS();
	sk_job *job = NULL;
	if (inputs) {   /* the inputs that change: each one of the call's, a Tensor, exported in its place */
		zend_string *k;
		zend_ulong h;
		zval *v;
		ZEND_HASH_FOREACH_KEY_VAL(inputs, h, k, v) {
			ZVAL_DEREF(v);
			zval *at = k ? zend_symtable_find(c->bindings, k) : zend_hash_index_find(c->bindings, h);
			if (!at) { zend_argument_value_error(1, "names an input the call was not prepared with ('%s'): prepare() it with that input", k ? ZSTR_VAL(k) : "(a number)"); goto out; }
			if (Z_TYPE_P(v) != IS_OBJECT || !buffers_is_tensor(Z_OBJ_P(v))) { zend_type_error("Input '%s' must be a Buffers\\Tensor, %s given", k ? ZSTR_VAL(k) : "", zend_zval_type_name(v)); goto out; }
			ZVAL_DEREF(at);
			if (Z_TYPE_P(at) == IS_OBJECT && Z_OBJ_P(at) == Z_OBJ_P(v)) continue;
			zval cp;
			ZVAL_COPY(&cp, v);
			if (k) zend_symtable_update(c->bindings, k, &cp); else zend_hash_index_update(c->bindings, h, &cp);
			c->stale = true;   /* (another tensor: its buffer is not among the call's) */
		} ZEND_HASH_FOREACH_END();
	}
	sk_backend_spec es;
	if (ps_eager_spec(&es)) {   /* eager mode: as computeInto() (one operation at a time) */
		zval iz, unused;
		ZVAL_ARR(&iz, c->into);
		ZVAL_UNDEF(&unused);
		ps_run_recipe(c->recipe, rt, c->bindings, NULL, 0, &iz, &unused);
		zval_ptr_dtor(&unused);
		goto out;
	}
	for (uint32_t i = 0; !c->stale && i < c->nbufs; i++) {
		int r = ps_buffer_ready(c->bufs[i], c->bases[i]);
		if (r < 0) goto out;
		if (r == 0) c->stale = true;
	}
	if (c->stale && !call_export(c, rt)) { c->stale = true; goto out; }
	if (!ps_upload_dirty()) goto out;
	sk_run_options o;
	memset(&o, 0, sizeof o);
	o.struct_size = sizeof o;
	o.outputs = c->req;
	o.noutputs = c->nreq;
	o.into = c->dlp;
	o.ninto = c->nreq;
	const bool ran = run_wait(rt, c->ri.b, c->ri.n, &o, &job) && !EG(exception);
	/* (the run wrote them, after a failure too: a host copy PHP read before is stale; the inputs too, a state updated in place. Before a promotion:
	 * a tensor made resident gets a new buffer and its host buffer, which c->bufs names without holding it, is freed) */
	if (ps_b4.invalidate) for (uint32_t i = 0; i < c->nbufs; i++) ps_b4.invalidate(c->bufs[i]);
	if (ran) {   /* (residency: a training step is a Call: its parameters and state cross every time) */
		const size_t cap = zend_hash_num_elements(c->bindings) + zend_hash_num_elements(c->into) + 1;
		const DLManagedTensorVersioned **ts = emalloc(cap * sizeof *ts);
		zend_object **os = emalloc(cap * sizeof *os);
		size_t n = 0;
		uint32_t i = 0;
		zval *bv, *iv;

		ZEND_HASH_FOREACH_VAL(c->bindings, bv) {
			ZVAL_DEREF(bv);
			if (i < c->ri.n && n < cap && c->ri.b[i].value.kind == SK_OPERAND_TENSOR && Z_TYPE_P(bv) == IS_OBJECT) { ts[n] = c->ri.b[i].value.u.tensor; os[n++] = Z_OBJ_P(bv); }
			i++;
		} ZEND_HASH_FOREACH_END();
		i = 0;
		ZEND_HASH_FOREACH_VAL(c->into, iv) {
			ZVAL_DEREF(iv);
			if (i < c->nreq && n < cap && Z_TYPE_P(iv) == IS_OBJECT) { ts[n] = c->dlp[i]; os[n++] = Z_OBJ_P(iv); }
			i++;
		} ZEND_HASH_FOREACH_END();
		if (residency_promote(ts, os, n)) c->stale = true;   /* (its buffers and DLPack tensors made again at the next run: the new buffers) */
		efree(ts); efree(os);
	}
out:
	if (job) sk_job_release(job);
	sk_graph_release(rt);
}

void ps_compute_expr(zend_object *self, HashTable *bindings, zend_object *into, zval *return_value)
{
	zval iz, unused;
	ZVAL_UNDEF(&unused);
	if (into) ZVAL_OBJ(&iz, into);
	ps_project_compute(NULL, self, bindings, NULL, 0, into ? &iz : NULL, return_value ? return_value : &unused);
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

PHP_METHOD(Skein_Graph, jsonSerialize)
{
	ZEND_PARSE_PARAMETERS_NONE();
	zend_throw_error(NULL, "a Graph is a recipe; use $graph->compute() for its numbers, or Skein\\save() for the recipe");
}

/* "Skein\Graph(x: Float32 [?, 3] -> y: Float32 [?, 3], z: Int64 [])": names, dtypes and shapes; never computes */
static void describe(smart_str *s, const sk_named_expr *v, size_t n, bool holes)
{
	bool first = true;

	for (size_t i = 0; i < n; i++) {
		sk_expr_info info;

		if (holes && (ps_is_parameter(sk_expr_binding_data(v[i].expr)) || ps_source_input(v[i].name))) continue;
		sk_expr_get_info(v[i].expr, &info);
		smart_str_append_printf(s, "%s%s: %s ", first ? "" : ", ", ps_unnamed_input(v[i].name) ? "(unnamed)" : v[i].name,
			info.dtype < 0 ? "?" : SK_DTYPE_IS_QUANT(info.dtype) ? sk_dtype_name(info.dtype) : buffers_dtype_describe(info.dtype)->name);
		first = false;
		if (info.ndim < 0) { smart_str_appends(s, "[unknown rank]"); continue; }
		smart_str_appendc(s, '[');
		for (int a = 0; a < info.ndim; a++) {
			if (a) smart_str_appends(s, ", ");
			if (info.dims[a].value >= 0) smart_str_append_long(s, info.dims[a].value); else smart_str_appendc(s, '?');
		}
		smart_str_appendc(s, ']');
	}
}

PHP_METHOD(Skein_Graph, __toString)
{
	ps_graph *g = graph_from(Z_OBJ_P(ZEND_THIS));
	const sk_named_expr *v;
	size_t n;
	smart_str s = {0};

	ZEND_PARSE_PARAMETERS_NONE();
	if (!g->g) { zend_throw_error(NULL, "This Graph was not constructed"); RETURN_THROWS(); }
	smart_str_appends(&s, "Skein\\Graph(");
	sk_graph_inputs(g->g, &v, &n);
	describe(&s, v, n, true);
	smart_str_appends(&s, " -> ");
	sk_graph_outputs(g->g, &v, &n);
	describe(&s, v, n, false);
	smart_str_appendc(&s, ')');
	RETURN_STR(smart_str_extract(&s));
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
		if (Z_TYPE_P(v) != IS_OBJECT || !instanceof_function(Z_OBJCE_P(v), buffers_get_class(BUFFERS_CE_TENSOR_AGGREGATE))) {
			if (Z_TYPE_P(v) == IS_ARRAY) zend_type_error("Output '%s': a PHP array is not a tensor; use Tensor::fromArray()", ZSTR_VAL(name));
			else zend_type_error("Output '%s' must be a Buffers\\TensorAggregate (an Expression, a Tensor), %s given", ZSTR_VAL(name), zend_zval_type_name(v));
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

PHP_METHOD(Skein_Graph, compute)
{
	HashTable *bindings;
	zval *names = NULL;
	int nnames = 0;
	ZEND_PARSE_PARAMETERS_START(1, -1) Z_PARAM_ARRAY_HT(bindings) Z_PARAM_VARIADIC('*', names, nnames) ZEND_PARSE_PARAMETERS_END();
	ps_project_compute(NULL, Z_OBJ_P(ZEND_THIS), bindings, names, nnames, NULL, return_value);
}

PHP_METHOD(Skein_Graph, computeInto)
{
	zval *outputs;
	HashTable *bindings;
	zval unused;
	ZEND_PARSE_PARAMETERS_START(2, 2) Z_PARAM_ARRAY(outputs) Z_PARAM_ARRAY_HT(bindings) ZEND_PARSE_PARAMETERS_END();
	ZVAL_UNDEF(&unused);
	ps_project_compute(NULL, Z_OBJ_P(ZEND_THIS), bindings, NULL, 0, outputs, &unused);
	zval_ptr_dtor(&unused);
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
			zend_value_error("The backend option '%s' cannot be encoded", k ? ZSTR_VAL(k) : "?");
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
	graph_handlers.compare = zend_objects_not_comparable;   /* (identity, like an enum case: docs/design/semantics.md) */
	INIT_CLASS_ENTRY(ce, "Skein\\Graph", class_Skein_Graph_methods);
	ps_ce_graph = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_graph->get_iterator = ps_not_iterable;
	zend_class_implements(ps_ce_graph, 1, php_json_serializable_ce);
	ps_ce_graph->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_graph->create_object = graph_create;
	buffers_declare_virtual_props(ps_ce_graph, props, 4);

	memcpy(&call_handlers, &std_object_handlers, sizeof call_handlers);
	call_handlers.offset = XtOffsetOf(ps_call, std);
	call_handlers.free_obj = call_free;
	call_handlers.clone_obj = NULL;
	INIT_CLASS_ENTRY(ce, "Skein\\Call", class_Skein_Call_methods);
	ps_ce_call = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_call->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_call->create_object = call_create;
	memcpy(&compiling_handlers, &std_object_handlers, sizeof compiling_handlers);
	compiling_handlers.offset = XtOffsetOf(ps_compiling, std);
	compiling_handlers.free_obj = compiling_free;
	compiling_handlers.clone_obj = NULL;
	INIT_CLASS_ENTRY(ce, "Skein\\Compiling", class_Skein_Compiling_methods);
	ps_ce_compiling = zend_register_internal_class_ex(&ce, NULL);
	ps_ce_compiling->ce_flags |= ZEND_ACC_FINAL | ZEND_ACC_NO_DYNAMIC_PROPERTIES | ZEND_ACC_NOT_SERIALIZABLE;
	ps_ce_compiling->create_object = compiling_create;
}
