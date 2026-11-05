/* Whole ONNX models as one external node (php-skein: Skein\onnx\load($path, ..., ['import' => false])), sessions of loaded models cached per process,
 * the plugin entry point and the plugin's own API (skein_onnxruntime.h). Ported from ext-buffers-onnx (model.c, buffers_onnx.c). */
#include "bo.h"
#include "skein_onnxruntime.h"
#include <pthread.h>
#include <sys/stat.h>

struct bo_loaded {
	uint32_t rc;
	OrtSession *session;
	uint32_t nin, nout;
	char **in_name, **out_name;
	int *in_dtype, *out_dtype;
	int *in_ndim, *out_ndim;
	int64_t (*in_dims)[SK_MAX_NDIM], (*out_dims)[SK_MAX_NDIM];
	char *key;
	struct bo_loaded *next;          /* the cache */
};

static bo_loaded *cache;
static pthread_mutex_t cache_lock = PTHREAD_MUTEX_INITIALIZER;

static void loaded_destroy(bo_loaded *m)
{
	if (m->session) bo_api->ReleaseSession(m->session);
	for (uint32_t i = 0; i < m->nin; i++) free(m->in_name[i]);
	for (uint32_t i = 0; i < m->nout; i++) free(m->out_name[i]);
	free(m->in_name); free(m->out_name); free(m->in_dtype); free(m->out_dtype); free(m->in_ndim); free(m->out_ndim);
	free(m->in_dims); free(m->out_dims); free(m->key);
	free(m);
}

void bo_loaded_release(bo_loaded *m)
{
	bool last;

	pthread_mutex_lock(&cache_lock);
	last = --m->rc == 0;
	pthread_mutex_unlock(&cache_lock);
	if (last) loaded_destroy(m);
}

uint32_t bo_loaded_nout(bo_loaded *m) { return m->nout; }

void bo_models_free(void)
{
	pthread_mutex_lock(&cache_lock);
	while (cache) {
		bo_loaded *m = cache;
		cache = m->next;
		if (--m->rc == 0) loaded_destroy(m);
	}
	pthread_mutex_unlock(&cache_lock);
	bo_sessions_free();
}

/* ---- metadata ---- */

static bool read_io(bo_loaded *m, bool input)
{
	size_t n;
	OrtAllocator *alloc;
	char ***names = input ? &m->in_name : &m->out_name;
	int **dts = input ? &m->in_dtype : &m->out_dtype, **nds = input ? &m->in_ndim : &m->out_ndim;
	int64_t (**dims)[SK_MAX_NDIM] = input ? &m->in_dims : &m->out_dims;

	if (!bo_check(bo_api->GetAllocatorWithDefaultOptions(&alloc))) return false;
	if (!bo_check(input ? bo_api->SessionGetInputCount(m->session, &n) : bo_api->SessionGetOutputCount(m->session, &n))) return false;
	*names = calloc(n ? n : 1, sizeof(char *));
	*dts = calloc(n ? n : 1, sizeof(int));
	*nds = calloc(n ? n : 1, sizeof(int));
	*dims = calloc(n ? n : 1, sizeof **dims);
	if (input) m->nin = (uint32_t)n; else m->nout = (uint32_t)n;
	for (size_t i = 0; i < n; i++) {
		char *name = NULL;
		OrtTypeInfo *ti = NULL;
		const OrtTensorTypeAndShapeInfo *tsi = NULL;
		ONNXType ot;
		ONNXTensorElementDataType et;
		size_t nd;
		int64_t dv[SK_MAX_NDIM * 4];

		if (!bo_check(input ? bo_api->SessionGetInputName(m->session, i, alloc, &name) : bo_api->SessionGetOutputName(m->session, i, alloc, &name))) return false;
		(*names)[i] = strdup(name);
		{ OrtStatus *fs = bo_api->AllocatorFree(alloc, name); if (fs) bo_api->ReleaseStatus(fs); }
		if (!bo_check(input ? bo_api->SessionGetInputTypeInfo(m->session, i, &ti) : bo_api->SessionGetOutputTypeInfo(m->session, i, &ti))) return false;
		if (!bo_check(bo_api->GetOnnxTypeFromTypeInfo(ti, &ot))) { bo_api->ReleaseTypeInfo(ti); return false; }
		if (ot != ONNX_TYPE_TENSOR) {
			bo_fail(SK_E_VALUE, "The model's %s '%s' is not a tensor (sequences, maps and optionals are not supported)", input ? "input" : "output", (*names)[i]);
			bo_api->ReleaseTypeInfo(ti);
			return false;
		}
		if (!bo_check(bo_api->CastTypeInfoToTensorInfo(ti, &tsi)) || !bo_check(bo_api->GetTensorElementType(tsi, &et)) || !bo_check(bo_api->GetDimensionsCount(tsi, &nd))) { bo_api->ReleaseTypeInfo(ti); return false; }
		(*dts)[i] = bo_dtype_from_onnx((int)et);
		if ((*dts)[i] < 0) {
			bo_fail(SK_E_VALUE, "The model's %s '%s' has the element type %d, which ONNX Runtime support here does not cover", input ? "input" : "output", (*names)[i], (int)et);
			bo_api->ReleaseTypeInfo(ti);
			return false;
		}
		if (nd > SK_MAX_NDIM) {
			bo_fail(SK_E_VALUE, "The model's %s '%s' has %zu dimensions; at most %d are supported", input ? "input" : "output", (*names)[i], nd, SK_MAX_NDIM);
			bo_api->ReleaseTypeInfo(ti);
			return false;
		}
		(*nds)[i] = (int)nd;
		if (!bo_check(bo_api->GetDimensions(tsi, dv, nd))) { bo_api->ReleaseTypeInfo(ti); return false; }
		for (size_t d = 0; d < nd; d++) (*dims)[i][d] = dv[d] < 0 ? -1 : dv[d];   /* symbolic and unknown dimensions are -1 */
		bo_api->ReleaseTypeInfo(ti);
	}
	return true;
}

static bo_loaded *loaded_open(const char *path, const bo_session_opts *opts)
{
	struct stat st;
	char ok[1200], key[2048];
	bo_loaded *m = NULL, *hit = NULL;

	if (stat(path, &st) != 0) { bo_fail(SK_E_IO, "Cannot read the ONNX model '%s'", path); return NULL; }
	bo_opts_key(opts, ok, sizeof ok);
	snprintf(key, sizeof key, "%s|%lld|%lld|%s", path, (long long)st.st_mtime, (long long)st.st_size, ok);
	pthread_mutex_lock(&cache_lock);
	for (bo_loaded *c = cache; c; c = c->next) if (!strcmp(c->key, key)) { hit = c; break; }
	if (hit) hit->rc++;
	pthread_mutex_unlock(&cache_lock);
	if (hit) return hit;
	m = calloc(1, sizeof *m);
	m->rc = 2;   /* the cache's and the caller's */
	m->key = strdup(key);
	m->session = bo_session_create(opts, NULL, 0, path);
	if (!m->session || !read_io(m, true) || !read_io(m, false)) { loaded_destroy(m); return NULL; }
	pthread_mutex_lock(&cache_lock);
	for (bo_loaded *c = cache; c; c = c->next) if (!strcmp(c->key, key)) { hit = c; break; }
	if (hit) {   /* another thread was faster */
		hit->rc++;
		pthread_mutex_unlock(&cache_lock);
		loaded_destroy(m);
		return hit;
	}
	m->next = cache;
	cache = m;
	pthread_mutex_unlock(&cache_lock);
	return m;
}

bo_loaded *bo_loaded_of(const sk_step *s, const bo_session_opts *opts)
{
	const sk_attr *a = bo_attr(s, "onnx_model");

	if (!a || a->kind != SK_ATTR_STRING) { bo_fail(SK_E_VALUE, "'%s' is not an ONNX model loaded by this backend", s->name ? s->name : "?"); return NULL; }
	return loaded_open(a->u.s, opts);
}

bool bo_loaded_run(bo_loaded *m, OrtValue **in, OrtValue **out)
{
	for (uint32_t i = 0; i < m->nin; i++) {
		OrtTensorTypeAndShapeInfo *info = NULL;
		ONNXTensorElementDataType et;

		if (!bo_check(bo_api->GetTensorTypeAndShape(in[i], &info))) return false;
		if (!bo_check(bo_api->GetTensorElementType(info, &et))) { bo_api->ReleaseTensorTypeAndShapeInfo(info); return false; }
		bo_api->ReleaseTensorTypeAndShapeInfo(info);
		if (bo_dtype_from_onnx((int)et) != m->in_dtype[i]) {
			return bo_fail(SK_E_VALUE, "Model input '%s' must be %s, got %s", m->in_name[i], bo_dt_name(m->in_dtype[i]),
				bo_dtype_from_onnx((int)et) < 0 ? "an unsupported type" : bo_dt_name(bo_dtype_from_onnx((int)et)));
		}
	}
	return bo_check(bo_api->Run(m->session, NULL, (const char *const *)m->in_name, (const OrtValue *const *)in, m->nin, (const char *const *)m->out_name, m->nout, out));
}

/* ---- the plugin's own API ---- */

SK_API void skein_onnxruntime_get_info(skein_onnxruntime_info *out)
{
	memset(out, 0, sizeof *out);
	out->available = bo_api != NULL;
	out->library = bo_library_path;
	out->version = bo_library_version;
	out->api_version = bo_api_version;
	out->header_api_version = ORT_API_VERSION;
	out->sessions = bo_api ? bo_sessions_count() : 0;
	out->error = bo_load_error;
	out->cuda_devices = bo_cuda_device_count();
	out->cuda_error = bo_cuda_error();
}

SK_API sk_status skein_onnxruntime_load_opaque(sk_context *ctx, const char *path, const char *const *options, size_t noptions, sk_graph **out)
{
	bo_session_opts opts;
	bo_loaded *m;
	sk_expr **inputs, **outs;
	sk_value *vals;
	sk_dtype *dts;
	int32_t *nds;
	const int64_t **dims;
	sk_external_def def;
	sk_attr attr;
	sk_named_expr *named;
	const char *backends[1] = { "onnxruntime" };
	sk_status st = SK_OK;

	if (!bo_require()) return SK_E_BACKEND;
	if (!bo_opts_parse(&opts, options, noptions)) return SK_E_VALUE;
	if (!(m = loaded_open(path, &opts))) return SK_E_BACKEND;
	inputs = calloc(m->nin + 1, sizeof *inputs);
	vals = calloc(m->nin + 1, sizeof *vals);
	outs = calloc(m->nout + 1, sizeof *outs);
	dts = calloc(m->nout + 1, sizeof *dts);
	nds = calloc(m->nout + 1, sizeof *nds);
	dims = calloc(m->nout + 1, sizeof *dims);
	named = calloc(m->nout + 1, sizeof *named);
	for (uint32_t i = 0; i < m->nin && st == SK_OK; i++) {
		sk_dim d[SK_MAX_NDIM];

		for (int k = 0; k < m->in_ndim[i]; k++) { d[k].value = m->in_dims[i][k]; d[k].symbol = NULL; d[k].name = NULL; }
		st = sk_input(ctx, m->in_name[i], (sk_dtype)m->in_dtype[i], m->in_ndim[i], d, &inputs[i]);
		vals[i].kind = SK_VALUE_EXPR;
		vals[i].u.expr = inputs[i];
	}
	for (uint32_t k = 0; k < m->nout; k++) { dts[k] = (sk_dtype)m->out_dtype[k]; nds[k] = m->out_ndim[k]; dims[k] = m->out_dims[k]; }
	if (st == SK_OK) {
		memset(&attr, 0, sizeof attr);
		attr.name = "onnx_model";
		attr.kind = SK_ATTR_STRING;
		attr.u.s = path;
		memset(&def, 0, sizeof def);
		def.struct_size = sizeof def;
		def.name = path;
		def.key = m->key;
		def.attrs = &attr;
		def.nattrs = 1;
		def.backends = backends;
		def.nbackends = 1;
		def.noutputs = m->nout;
		def.output_dtypes = dts;
		def.output_ndims = nds;
		def.output_dims = dims;
		st = sk_external(ctx, &def, vals, m->nin, outs, m->nout);
	}
	if (st == SK_OK) {
		for (uint32_t k = 0; k < m->nout; k++) { named[k].name = m->out_name[k]; named[k].expr = outs[k]; }
		st = sk_graph_create(ctx, named, m->nout, NULL, 0, out);
	}
	for (uint32_t i = 0; i < m->nin; i++) sk_expr_release(inputs[i]);
	for (uint32_t k = 0; k < m->nout; k++) sk_expr_release(outs[k]);
	free(inputs); free(vals); free(outs); free(dts); free(nds); free(dims); free(named);
	bo_loaded_release(m);
	return st;
}

/* ---- save ---- */

typedef struct {
	const sk_graph_program *e;
	OrtValue **pv;       /* per slot: the value of a captured tensor */
	void **ptmp;
	uint8_t (*sb)[16];   /* per slot: the bytes of a scalar */
	int64_t dims[SK_MAX_NDIM];
} save_consts;

static bool save_const_get(void *ctx, int32_t slot, int *dtype, const int64_t **dims, int *ndim, const void **raw, size_t *len)
{
	save_consts *sc = ctx;
	const sk_step *s = &sc->e->program->steps[slot];
	int64_t count = 1;

	if (s->kind == SK_STEP_PARAM) {
		void *data = NULL;

		if (!sc->pv[slot]) {
			sc->pv[slot] = bo_value_from_tensor(sc->e->params[s->index], &sc->ptmp[slot]);
			if (!sc->pv[slot]) return false;
		}
		if (!bo_check(bo_api->GetTensorMutableData(sc->pv[slot], &data))) return false;
		for (int i = 0; i < s->ndim; i++) { sc->dims[i] = s->dims[i]; count *= s->dims[i]; }
		*dtype = s->dtype; *dims = sc->dims; *ndim = s->ndim; *raw = data;
		*len = (size_t)count * bo_dt_size(s->dtype);
		return true;
	}
	if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) {
		const sk_scalar *v = &sc->e->scalars[s->index];

		if (s->dtype == SK_FLOAT16 || s->dtype == SK_FLOAT32 || s->dtype == SK_FLOAT64 || s->dtype == SK_BFLOAT16) bo_convert(SK_FLOAT64, &v->d, s->dtype, sc->sb[slot]);
		else bo_convert(SK_INT64, &v->i, s->dtype, sc->sb[slot]);
		*dtype = s->dtype; *dims = NULL; *ndim = 0; *raw = sc->sb[slot];
		*len = bo_dt_size(s->dtype);
		return true;
	}
	return false;
}

SK_API sk_status skein_onnxruntime_save(const sk_graph *g, const char *path)
{
	sk_graph_program e;
	const sk_program *p;
	int32_t *steps;
	uint32_t n = 0;
	char why[200], err[300];
	const char **slot_names;
	save_consts sc = {0};
	bo_job job;
	bo_model m;
	FILE *f;
	bool ok = true;
	sk_status st = SK_OK;

	if (!bo_require()) return SK_E_BACKEND;
	if (bo_host->graph_program(g, &e) != SK_OK) return sk_last_error()->status;
	p = e.program;
	steps = malloc((p->nsteps ? p->nsteps : 1) * sizeof(int32_t));
	slot_names = calloc(p->nsteps ? p->nsteps : 1, sizeof(char *));
	sc.e = &e;
	sc.pv = calloc(p->nsteps ? p->nsteps : 1, sizeof(OrtValue *));
	sc.ptmp = calloc(p->nsteps ? p->nsteps : 1, sizeof(void *));
	sc.sb = calloc(p->nsteps ? p->nsteps : 1, 16);
	for (uint32_t i = 0; i < p->nsteps && ok; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) continue;
		if ((s->op == SKOP_EXTERNAL && bo_attr(s, "onnx_model")) || (s->op == SKOP_EXTERNAL_OUTPUT && bo_attr(&p->steps[s->operands[0]], "onnx_model"))) {
			ok = bo_fail(SK_E_BACKEND, "save(): graphs that contain a whole loaded ONNX model (load() with import false) are not supported");
		} else if (!bo_step_supported(p, i, why, sizeof why)) {
			ok = bo_fail(SK_E_BACKEND, "save(): cannot be written as ONNX: %s", why);
		}
		steps[n++] = (int32_t)i;
	}
	for (uint32_t i = 0; i < e.ninputs && ok; i++) {
		if (e.input_names[i][0] == '_') { ok = bo_fail(SK_E_VALUE, "save(): the input name '%s' starts with an underscore, which is reserved", e.input_names[i]); break; }
		if (!bo_onnx_type(p->steps[e.input_steps[i]].dtype)) { ok = bo_fail(SK_E_VALUE, "save(): input '%s' has a dtype ONNX cannot represent", e.input_names[i]); break; }
		slot_names[e.input_steps[i]] = e.input_names[i];
	}
	for (uint32_t i = 0; i < e.noutputs && ok; i++) {
		for (uint32_t j = 0; j < e.ninputs && ok; j++) {
			if (!strcmp(e.output_names[i], e.input_names[j])) ok = bo_fail(SK_E_VALUE, "save(): the output '%s' has the name of an input; a model cannot have both", e.output_names[i]);
		}
		if (!ok) break;
		if (e.output_names[i][0] == '_') ok = bo_fail(SK_E_VALUE, "save(): the output name '%s' starts with an underscore, which is reserved", e.output_names[i]);
		else if (!bo_onnx_type(p->steps[e.output_steps[i]].dtype)) ok = bo_fail(SK_E_VALUE, "save(): output '%s' has a dtype ONNX cannot represent", e.output_names[i]);
	}
	if (ok) {
		bo_consts consts = { save_const_get, &sc, NULL };

		job = (bo_job){ steps, n, e.output_steps, e.output_names, e.noutputs, slot_names, &consts, false, false };
		sk_last_error();
		if (!bo_translate(p, &job, &m, err, sizeof err)) {
			ok = bo_fail(SK_E_BACKEND, "save(): cannot be written as ONNX: %s", err);
		} else {
			if (!(f = fopen(path, "wb"))) ok = bo_fail(SK_E_IO, "save(): cannot open '%s' for writing", path);
			else {
				if (fwrite(m.model, 1, m.model_len, f) != m.model_len) ok = bo_fail(SK_E_IO, "save(): could not write %s", path);
				if (fclose(f) != 0 && ok) ok = bo_fail(SK_E_IO, "save(): could not write %s", path);
			}
			bo_model_free(&m);
		}
	}
	if (!ok) st = sk_last_error()->status != SK_OK ? sk_last_error()->status : SK_E_BACKEND;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (sc.pv[i]) bo_api->ReleaseValue(sc.pv[i]);
		free(sc.ptmp[i]);
	}
	free(sc.pv); free(sc.ptmp); free(sc.sb); free(slot_names); free(steps);
	bo_host->graph_program_release(&e);
	return st;
}

/* ---- the plugin entry point ---- */

SK_API sk_status skein_plugin_init(const sk_host_api *host, sk_register_backend_fn reg)
{
	if (!host || host->abi_version != SKEIN_PLUGIN_ABI_VERSION) return SK_E_STATE;
	bo_host = host;
	bo_ort_load();   /* without the library the plugin still loads: no backend, and its API says why */
	return bo_register(reg);
}
