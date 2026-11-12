/* The "onnxruntime" backend: programs are translated to ONNX models (build.c) and run by ONNX Runtime sessions. Ported from ext-buffers-onnx
 * (backend.c): tensors are DLPack now, errors go through the host, and runs that the reference backend defines (empty tensors, errors it
 * words) are handed back to libskein with SK_E_UNSUPPORTED.
 *
 * A plan is a list of segments in program order: a model segment (a run of ordinary steps, translated to one model and one session) or an
 * external segment (a loaded model, see model.c). Values that cross a segment boundary stay ORT values. Read-only captured tensors are
 * initializers of the model (the plan holds them: SK_BACKEND_CONST_PARAMS); writable ones and scalars are session inputs. Outputs are
 * ORT-allocated values handed over as DLPack tensors. */
#include "bo.h"
#include <unistd.h>
#include <pthread.h>

typedef struct {
	bool external;
	bo_model m;                  /* model segment */
	OrtSession *session;
	bool own_session;            /* made for this plan (it holds the values of captured tensors), not shared */
	int32_t ext_step;            /* external segment: the EXTERNAL step */
	bo_loaded *loaded;
	int32_t *out_slots;          /* the EXTERNAL_OUTPUT step of each output of the model, -1 if unused */
	uint32_t nouts;
	bool graph;                  /* a CUDA graph session: runs with the same addresses and shapes as an earlier one replay its captured graph */
	OrtRunOptions *ro_off;       /* gpu_graph_id -1: no capture (the addresses of this run are not fixed) */
	struct { uint64_t sig; OrtIoBinding *bind; OrtRunOptions *ro; void **mem; uint32_t nmem; } gc[8];
	uint32_t ngc;
} seg;

typedef struct {
	const sk_program *prog;
	seg *segs;
	uint32_t nseg;
	bool has_external;           /* the reference backend cannot run this plan (external nodes, or a plan on a device) */
	int dev;                     /* -1: the host, else the CUDA device that the plan runs on (outputs stay there) */
} oplan;

OrtMemoryInfo *bo_cpu_info;

/* ---- tensors <-> OrtValues ---- */

static bool host_tensor(const DLManagedTensorVersioned *t)
{
	int d = t->dl_tensor.device.device_type;
	return d == kDLCPU || d == kDLCUDAHost || d == kDLCUDAManaged;
}

static int dtype_of(const DLManagedTensorVersioned *t)
{
	sk_dtype dt;
	return sk_dtype_from_dlpack(t->dl_tensor.dtype, &dt) == SK_OK ? (int)dt : -1;
}

static void strides_of(const DLTensor *t, int64_t *st)
{
	int64_t acc = 1;
	for (int i = t->ndim - 1; i >= 0; i--) { st[i] = t->strides ? t->strides[i] : acc; acc *= t->shape[i] ? t->shape[i] : 1; }
}

static bool contiguous(const DLTensor *t, int64_t *count)
{
	int64_t st[SK_MAX_NDIM], acc = 1;
	bool c = true;

	strides_of(t, st);
	*count = 1;
	for (int i = t->ndim - 1; i >= 0; i--) {
		if (t->shape[i] > 1 && st[i] != acc) c = false;
		acc *= t->shape[i] ? t->shape[i] : 1;
		*count *= t->shape[i];
	}
	return c;
}

static uint8_t *data_of(const DLManagedTensorVersioned *t) { return (uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset; }

OrtValue *bo_value_from_tensor(const DLManagedTensorVersioned *t, void **tmp)
{
	const DLTensor *dl = &t->dl_tensor;
	int dt = dtype_of(t), ot = dt >= 0 ? bo_onnx_type(dt) : 0;
	int64_t count;
	bool cont = contiguous(dl, &count);
	uint8_t *data = data_of(t);
	OrtValue *v = NULL;
	size_t es = bo_dt_size(dt);

	*tmp = NULL;
	if (!host_tensor(t)) {
		if (dl->device.device_type != kDLCUDA || !ot) { bo_fail(SK_E_DEVICE, "ONNX Runtime computes on host memory and on CUDA devices; move the tensor with Tensor::to()"); return NULL; }
		if (!cont) { bo_fail(SK_E_VALUE, "A tensor on CUDA must be contiguous to be used by ONNX Runtime"); return NULL; }
		if (!bo_check(bo_api->CreateTensorWithDataAsOrtValue(bo_cuda_meminfo(dl->device.device_id), data, (size_t)count * es, dl->shape, (size_t)dl->ndim, (ONNXTensorElementDataType)ot, &v))) return NULL;
		return v;
	}
	if (!ot) { bo_fail(SK_E_TYPE, "ONNX Runtime has no kernels for dtype %s", bo_dt_name(dt)); return NULL; }
	if (!cont) {   /* a contiguous copy */
		int64_t idx[SK_MAX_NDIM] = {0}, st[SK_MAX_NDIM], off = 0;
		uint8_t *dst = malloc(count ? (size_t)count * es : 1);

		strides_of(dl, st);
		for (int64_t k = 0; k < count; k++) {
			memcpy(dst + k * es, data + off * (int64_t)es, es);
			for (int a = dl->ndim - 1; a >= 0; a--) {
				off += st[a];
				if (++idx[a] < dl->shape[a]) break;
				off -= st[a] * dl->shape[a];
				idx[a] = 0;
			}
		}
		*tmp = data = dst;
	}
	if (!bo_cpu_info || !bo_check(bo_api->CreateTensorWithDataAsOrtValue(bo_cpu_info, data, (size_t)count * es, dl->shape, (size_t)dl->ndim, (ONNXTensorElementDataType)ot, &v))) {
		if (*tmp) { free(*tmp); *tmp = NULL; }
		return NULL;
	}
	return v;
}

/* a result of ONNX Runtime as DLPack: the tensor owns the OrtValue */
typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; OrtValue *v; void *cuda_mem; } bo_out;

static void out_deleter(DLManagedTensorVersioned *m)
{
	bo_out *o = m->manager_ctx;

	if (o->v) bo_api->ReleaseValue(o->v);
	if (o->cuda_mem) bo_cuda_release(o->cuda_mem);
	free(o);
}

static void moved_deleter(DLManagedTensorVersioned *m);
bool bo_is_ours(const DLManagedTensorVersioned *t) { return t && (t->deleter == out_deleter || t->deleter == moved_deleter); }

static bo_out *out_new(int dt, int nd, const int64_t *dims, void *data, DLDevice dev)
{
	bo_out *o = calloc(1, sizeof *o);
	int64_t acc = 1;
	DLDataType d;

	sk_dtype_to_dlpack((sk_dtype)dt, &d);
	for (int i = nd - 1; i >= 0; i--) { o->shape[i] = dims[i]; o->strides[i] = acc; acc *= dims[i] ? dims[i] : 1; }
	o->m.version.major = DLPACK_MAJOR_VERSION;
	o->m.version.minor = DLPACK_MINOR_VERSION;
	o->m.manager_ctx = o;
	o->m.deleter = out_deleter;
	o->m.dl_tensor.data = data;
	o->m.dl_tensor.device = dev;
	o->m.dl_tensor.ndim = nd;
	o->m.dl_tensor.dtype = d;
	o->m.dl_tensor.shape = o->shape;
	o->m.dl_tensor.strides = o->strides;
	return o;
}

DLManagedTensorVersioned *bo_tensor_from_value(OrtValue *v)
{
	OrtTensorTypeAndShapeInfo *info = NULL;
	ONNXTensorElementDataType et;
	size_t nd;
	int64_t dims[SK_MAX_NDIM];
	void *data = NULL;
	int dt;
	DLDevice dev = { kDLCPU, 0 };
	const OrtMemoryInfo *mi = NULL;
	bo_out *o;

	if (!bo_check(bo_api->GetTensorTypeAndShape(v, &info))) goto fail;
	if (!bo_check(bo_api->GetTensorElementType(info, &et)) || !bo_check(bo_api->GetDimensionsCount(info, &nd))) goto fail_info;
	if (nd > SK_MAX_NDIM) { bo_fail(SK_E_VALUE, "An ONNX Runtime output has %zu dimensions; at most %d are supported", nd, SK_MAX_NDIM); goto fail_info; }
	if (!bo_check(bo_api->GetDimensions(info, dims, nd))) goto fail_info;
	bo_api->ReleaseTensorTypeAndShapeInfo(info);
	dt = bo_dtype_from_onnx((int)et);
	if (dt < 0) { bo_fail(SK_E_VALUE, "An ONNX Runtime output has the element type %d, which has no dtype here", (int)et); goto fail; }
	if (!bo_check(bo_api->GetTensorMutableData(v, &data))) goto fail;
	if (!bo_check(bo_api->GetTensorMemoryInfo(v, &mi))) goto fail;
	{
		OrtMemoryInfoDeviceType dtype = OrtMemoryInfoDeviceType_CPU;
		int did = 0;

		if (bo_api_version >= 20) bo_api->MemoryInfoGetDeviceType(mi, &dtype);
		if (dtype == OrtMemoryInfoDeviceType_GPU) {
			OrtStatus *ist = bo_api->MemoryInfoGetId(mi, &did);
			if (ist) bo_api->ReleaseStatus(ist);
			dev.device_type = kDLCUDA;
			dev.device_id = did;
		}
	}
	o = out_new(dt, (int)nd, dims, data, dev);
	o->v = v;
	return &o->m;
fail_info:
	bo_api->ReleaseTensorTypeAndShapeInfo(info);
fail:
	bo_api->ReleaseValue(v);
	return NULL;
}

/* ---- compile ---- */

static void plan_free(void *state, void *p)
{
	oplan *pl = p;

	(void)state;
	for (uint32_t i = 0; i < pl->nseg; i++) {
		seg *s = &pl->segs[i];

		for (uint32_t g = 0; g < s->ngc; g++) {
			bo_api->ReleaseIoBinding(s->gc[g].bind);
			bo_api->ReleaseRunOptions(s->gc[g].ro);
			for (uint32_t q = 0; q < s->gc[g].nmem; q++) bo_cuda_release(s->gc[g].mem[q]);
			free(s->gc[g].mem);
		}
		if (s->ro_off) bo_api->ReleaseRunOptions(s->ro_off);
		if (s->session) { if (s->own_session) bo_session_release(s->session); else bo_session_unref(s->session); }
		bo_model_free(&s->m);
		free(s->out_slots);
		if (s->loaded) bo_loaded_release(s->loaded);
	}
	free(pl->segs);
	free(pl);
}

/* Captured tensors that cannot change (read-only memory: weights mapped from a file) become initializers of the model: ONNX Runtime pre-packs and
 * folds with them, which makes a language model about twice as fast as with the same weights passed in at every run. Writable tensors stay inputs. */
typedef struct { const sk_program *p; int64_t dims[SK_MAX_NDIM]; uint32_t used; } param_consts;

static bool param_const_get(void *ctx, int32_t slot, int *dtype, const int64_t **dims, int *ndim, const void **raw, size_t *len)
{
	param_consts *pc = ctx;
	const sk_step *s = &pc->p->steps[slot];
	const DLManagedTensorVersioned *t;
	int64_t st[SK_MAX_NDIM], acc = 1;
	int dt;
	bool packed4;

	if (s->kind != SK_STEP_PARAM || !pc->p->params) return false;
	t = pc->p->params[s->index];
	dt = dtype_of(t);
	packed4 = dt == SK_UINT4 || dt == SK_INT4;   /* the blob of a 4-bit weight: two values to a byte, the first in the low nibble: ONNX Runtime sees UInt8 */
	if (!host_tensor(t) || !(t->flags & DLPACK_FLAG_BITMASK_READ_ONLY) || (!packed4 && !bo_onnx_type(dt)) || t->dl_tensor.ndim > SK_MAX_NDIM) return false;
	strides_of(&t->dl_tensor, st);
	for (int i = t->dl_tensor.ndim - 1; i >= 0; i--) {
		if (t->dl_tensor.shape[i] == 0) return false;
		if (t->dl_tensor.shape[i] > 1 && st[i] != acc) return false;   /* contiguous only */
		acc *= t->dl_tensor.shape[i];
		pc->dims[i] = t->dl_tensor.shape[i];
	}
	if (packed4) {
		if (t->dl_tensor.ndim < 1 || (acc & 1) || (pc->dims[t->dl_tensor.ndim - 1] & 1)) return false;
		pc->dims[t->dl_tensor.ndim - 1] /= 2;
		*dtype = SK_UINT8; *dims = pc->dims; *ndim = t->dl_tensor.ndim; *raw = data_of(t);
		*len = (size_t)acc / 2;
		pc->used++;
		return true;
	}
	*dtype = dt; *dims = pc->dims; *ndim = t->dl_tensor.ndim; *raw = data_of(t);
	*len = (size_t)acc * bo_dt_size(dt);
	pc->used++;
	return true;
}

static bool param_const_origin(void *ctx, int32_t slot, const char **path, uint64_t *off)
{
	param_consts *pc = ctx;
	const sk_step *s = &pc->p->steps[slot];

	if (s->kind != SK_STEP_PARAM || !pc->p->param_paths || !pc->p->param_paths[s->index]) return false;
	*path = pc->p->param_paths[s->index];
	*off = pc->p->param_offsets[s->index];
	return true;
}

static bool seg_flush(oplan *pl, const sk_program *p, int32_t *steps, uint32_t *n, bool *keep, const bo_session_opts *opts, uint32_t *cap)
{
	seg *s;
	char err[300];
	int32_t *oslots;
	char **onames;
	uint32_t nout = 0;
	bool tr;

	if (*n == 0) return true;
	oslots = malloc((p->nsteps ? p->nsteps : 1) * sizeof(int32_t));
	onames = malloc((p->nsteps ? p->nsteps : 1) * sizeof(char *));
	if (pl->nseg == *cap) { *cap = *cap ? *cap * 2 : 4; pl->segs = realloc(pl->segs, *cap * sizeof(seg)); }
	s = &pl->segs[pl->nseg];
	memset(s, 0, sizeof *s);
	pl->nseg++;
	for (uint32_t i = 0; i < *n; i++) {
		if (keep[steps[i]]) {
			char buf[32];

			snprintf(buf, sizeof buf, "_o%d", steps[i]);
			oslots[nout] = steps[i];
			onames[nout++] = strdup(buf);
		}
	}
	{
		param_consts pc = { p };
		bo_consts consts = { param_const_get, &pc, param_const_origin };
		bo_job job = { steps, *n, oslots, (const char *const *)onames, nout, NULL, p->params ? &consts : NULL, opts->cuda, opts->session_dir[0] != 0 && !(opts->cuda && opts->shared_weights) };   /* (shared device weights: given as memory) */
		job.cuda_kernels = opts->cuda && bo_have_cuda_ops() && !opts->no_plugin_kernels;

		double t0 = bo_now();
		tr = bo_translate(p, &job, &s->m, err, sizeof err);
		if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] onnxruntime: translation of %u steps to ONNX %.2f s\n", *n, bo_now() - t0);
		s->own_session = pc.used > 0;
	}
	for (uint32_t i = 0; i < nout; i++) free(onames[i]);
	free(oslots); free(onames);
	if (!tr) return bo_fail(SK_E_VALUE, "The onnxruntime backend cannot translate this graph: %s", err);
	if (getenv("SKEIN_ONNXRUNTIME_DUMP")) {   /* debugging aid: write the model to $SKEIN_ONNXRUNTIME_DUMP/model-<pid>-<n>.onnx */
		static int dump_n;
		char path[1024];
		FILE *f;

		snprintf(path, sizeof path, "%s/model-%d-%d.onnx", getenv("SKEIN_ONNXRUNTIME_DUMP"), (int)getpid(), dump_n++);
		if ((f = fopen(path, "wb"))) { fwrite(s->m.model, 1, s->m.model_len, f); fclose(f); }
	}
	if (s->own_session) {   /* the model holds the values of captured tensors: not shared, and its bytes are not needed any more */
		double ts = bo_now();
		s->session = bo_session_create_ext(opts, s->m.model, s->m.model_len, NULL, &s->m);
		if (getenv("SKEIN_TIMING")) fprintf(stderr, "[timing] onnxruntime: segment session in all %.2f s\n", bo_now() - ts);
		free(s->m.model);
		s->m.model = NULL;
		s->m.model_len = 0;
	} else {
		s->session = bo_session_shared(opts, s->m.model, s->m.model_len);
	}
	s->graph = opts->cuda && opts->cuda_graph;
	*n = 0;
	return s->session != NULL;
}

/* an ONNX node or a named operation (translated into the segment's model), not a whole loaded model (a segment of its own) */
static bool is_node(const sk_step *s)
{
	return (s->op == SKOP_EXTERNAL && !bo_attr(s, "onnx_model")) || SKOP_IS_NAMED(s->op);
}

static sk_status bo_compile(void *state, const sk_program *p, const char *const *options, size_t noptions, void **plan_out)
{
	oplan *pl = NULL;
	bo_session_opts opts;
	int32_t *seg_of, *cur;
	bool *keep;
	uint32_t ncur = 0, cap = 0;
	char why[200];
	bool ok = true;

	(void)state;
	if (!bo_require()) return SK_E_BACKEND;
	if (!bo_opts_parse(&opts, options, noptions)) return bo_host->fail(SK_E_VALUE, sk_last_error()->message);
	opts.deterministic = p->deterministic > 0;
	for (uint32_t i = 0; i < p->nsteps; i++) {   /* a Float32 product at 'highest': ONNX Runtime's CUDA provider without TF32 (its default is TF32: 'high') */
		const sk_step *q = &p->steps[i];
		if (q->kind == SK_STEP_OP && q->op == SKOP_MATMUL && p->steps[q->operands[0]].dtype == SK_FLOAT32 && p->steps[q->operands[1]].dtype == SK_FLOAT32
			&& sk_step_precision(p, q) == SK_PRECISION_HIGHEST) opts.no_tf32 = true;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!bo_step_supported(p, i, why, sizeof why)) { bo_fail(SK_E_VALUE, "The onnxruntime backend cannot run this graph: %s", why); return SK_E_VALUE; }
	}
	seg_of = malloc((p->nsteps ? p->nsteps : 1) * sizeof(int32_t));
	cur = malloc((p->nsteps ? p->nsteps : 1) * sizeof(int32_t));
	keep = calloc(p->nsteps ? p->nsteps : 1, 1);
	/* which segment defines each step, and which results are needed outside their segment */
	{
		int32_t sg = 0;

		for (uint32_t i = 0; i < p->nsteps; i++) {
			const sk_step *s = &p->steps[i];

			seg_of[i] = -1;
			if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) continue;
			if (s->op == SKOP_EXTERNAL && !is_node(s)) { sg += ncur ? 1 : 0; ncur = 0; seg_of[i] = sg++; continue; }
			if (s->op == SKOP_RESULT && !is_node(&p->steps[s->operands[0]])) { seg_of[i] = seg_of[s->operands[0]]; continue; }
			seg_of[i] = sg;
			ncur++;
		}
		ncur = 0;
	}
	for (uint32_t i = 0; i < p->nsteps; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind != SK_STEP_OP) continue;
		for (uint32_t j = 0; j < s->noperands; j++) {
			int32_t sl = s->operands[j];

			if (seg_of[sl] >= 0 && seg_of[sl] != seg_of[i]) keep[sl] = true;
			if (s->op == SKOP_RESULT && !is_node(&p->steps[sl])) keep[sl] = false;
		}
	}
	for (uint32_t i = 0; i < p->noutputs; i++) keep[p->outputs[i]] = true;
	pl = calloc(1, sizeof *pl);
	pl->prog = p;
	pl->dev = opts.cuda ? opts.cuda_device : -1;
	for (uint32_t i = 0; i < p->nsteps && ok; i++) {
		const sk_step *s = &p->steps[i];

		if (s->kind != SK_STEP_OP || s->op == SKOP_CONSTANT) continue;
		if (s->op == SKOP_RESULT && !is_node(&p->steps[s->operands[0]])) continue;
		if (s->op == SKOP_EXTERNAL && !is_node(s)) {
			seg *e;

			ok = seg_flush(pl, p, cur, &ncur, keep, &opts, &cap);
			if (!ok) break;
			if (pl->nseg == cap) { cap = cap ? cap * 2 : 4; pl->segs = realloc(pl->segs, cap * sizeof(seg)); }
			e = &pl->segs[pl->nseg++];
			memset(e, 0, sizeof *e);
			e->external = true;
			e->ext_step = (int32_t)i;
			e->loaded = bo_loaded_of(s, &opts);
			if (!e->loaded) { ok = false; break; }
			e->nouts = bo_loaded_nout(e->loaded);
			e->out_slots = malloc((e->nouts ? e->nouts : 1) * sizeof(int32_t));
			for (uint32_t k = 0; k < e->nouts; k++) e->out_slots[k] = -1;   /* an output that nothing uses has no slot */
			for (uint32_t j = 0; j < p->nsteps; j++) {
				const sk_step *o = &p->steps[j];

				if (o->kind == SK_STEP_OP && o->op == SKOP_RESULT && o->operands[0] == (int32_t)i && (uint32_t)o->iv[0] < e->nouts) e->out_slots[o->iv[0]] = (int32_t)j;
			}
			continue;
		}
		cur[ncur++] = (int32_t)i;
	}
	if (ok) ok = seg_flush(pl, p, cur, &ncur, keep, &opts, &cap);
	if (pl->dev >= 0) pl->has_external = true;   /* the reference backend does not run on the device */
	for (uint32_t i = 0; i < p->nsteps; i++) if (p->steps[i].kind == SK_STEP_OP && p->steps[i].op == SKOP_EXTERNAL) pl->has_external = true;   /* the reference backend cannot run these */
	free(seg_of); free(cur); free(keep);
	if (!ok) {
		sk_status st = sk_last_error()->status;
		plan_free(NULL, pl);
		return st != SK_OK ? st : SK_E_BACKEND;
	}
	*plan_out = pl;
	return SK_OK;
}

/* ---- run ---- */

typedef struct {
	const oplan *pl;
	OrtValue **vals;       /* per slot */
	bool *owned;
	void **tmps; uint32_t ntmp, captmp;
	uint8_t (*sbuf)[16];
} run;

static void run_init(run *r, const oplan *pl)
{
	uint32_t n = pl->prog->nsteps ? pl->prog->nsteps : 1;

	memset(r, 0, sizeof *r);
	r->pl = pl;
	r->vals = calloc(n, sizeof(OrtValue *));
	r->owned = calloc(n, 1);
	r->sbuf = calloc(n, 16);
}

static void run_free(run *r)
{
	for (uint32_t i = 0; i < r->pl->prog->nsteps; i++) if (r->vals[i] && r->owned[i]) bo_api->ReleaseValue(r->vals[i]);
	for (uint32_t i = 0; i < r->ntmp; i++) free(r->tmps[i]);
	free(r->tmps);
	free(r->vals); free(r->owned); free(r->sbuf);
}

/* the bytes of a scalar constant as the model sees it */
static void scalar_bytes(const sk_step *st, const sk_scalar *sc, uint8_t *buf)
{
	if (st->dtype == SK_FLOAT16 || st->dtype == SK_FLOAT32 || st->dtype == SK_FLOAT64 || st->dtype == SK_BFLOAT16) bo_convert(SK_FLOAT64, &sc->d, st->dtype, buf);
	else bo_convert(SK_INT64, &sc->i, st->dtype, buf);
}

static OrtValue *slot_value(run *r, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, int32_t slot)
{
	const sk_step *s = &r->pl->prog->steps[slot];
	void *tmp = NULL;
	OrtValue *v;

	if (r->vals[slot]) return r->vals[slot];
	if (s->kind == SK_STEP_PARAM) v = bo_value_from_tensor(params[s->index], &tmp);
	else if (s->kind == SK_STEP_INPUT) v = bo_value_from_tensor(inputs[s->index], &tmp);
	else if (s->kind == SK_STEP_OP && s->op == SKOP_CONSTANT) {
		uint8_t *buf = r->sbuf[slot];

		scalar_bytes(s, &scalars[s->index], buf);
		v = NULL;
		if (!bo_cpu_info || !bo_check(bo_api->CreateTensorWithDataAsOrtValue(bo_cpu_info, buf, bo_dt_size(s->dtype), NULL, 0, (ONNXTensorElementDataType)bo_onnx_type(s->dtype), &v))) return NULL;
	} else {
		bo_fail(SK_E_INTERNAL, "Internal error: slot %d has no value", slot);
		return NULL;
	}
	if (!v) return NULL;
	if (tmp) {
		if (r->ntmp == r->captmp) { r->captmp = r->captmp ? r->captmp * 2 : 4; r->tmps = realloc(r->tmps, r->captmp * sizeof(void *)); }
		r->tmps[r->ntmp++] = tmp;
	}
	r->vals[slot] = v;
	r->owned[slot] = true;
	return v;
}

static bool any_empty(const sk_program *p, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs)
{
	for (uint32_t i = 0; i < p->nparams + p->ninputs; i++) {
		const DLManagedTensorVersioned *t = i < p->nparams ? params[i] : inputs[i - p->nparams];

		for (int a = 0; a < t->dl_tensor.ndim; a++) if (t->dl_tensor.shape[a] == 0) return true;
	}
	return false;
}

/* ---- writing results into existing tensors ---- */

typedef struct { const uint8_t *lo, *hi; } extent;

static void tensor_extent(const DLManagedTensorVersioned *t, extent *x)
{
	int64_t st[SK_MAX_NDIM], a = 0, b = 0;
	size_t es = bo_dt_size(dtype_of(t));
	const uint8_t *base = data_of(t);

	strides_of(&t->dl_tensor, st);
	for (int i = 0; i < t->dl_tensor.ndim; i++) {
		if (t->dl_tensor.shape[i] == 0) { x->lo = x->hi = base; return; }
		if (st[i] < 0) a += st[i] * (t->dl_tensor.shape[i] - 1); else b += st[i] * (t->dl_tensor.shape[i] - 1);
	}
	x->lo = base + a * (int64_t)es;
	x->hi = base + (b + 1) * (int64_t)es;
}

static bool same_tensor(const DLManagedTensorVersioned *a, const DLManagedTensorVersioned *b)
{
	int64_t sa[SK_MAX_NDIM], sb[SK_MAX_NDIM];

	if (a == b) return true;
	if (data_of(a) != data_of(b) || a->dl_tensor.ndim != b->dl_tensor.ndim || a->dl_tensor.device.device_type != b->dl_tensor.device.device_type) return false;
	strides_of(&a->dl_tensor, sa);
	strides_of(&b->dl_tensor, sb);
	for (int i = 0; i < a->dl_tensor.ndim; i++) if (a->dl_tensor.shape[i] != b->dl_tensor.shape[i] || sa[i] != sb[i]) return false;
	return true;
}

/* How many steps read slot `slot` */
static uint32_t consumers(const sk_program *p, int32_t slot)
{
	uint32_t n = 0;

	for (uint32_t i = 0; i < p->nsteps; i++) for (uint32_t j = 0; j < p->steps[i].noperands; j++) if (p->steps[i].operands[j] == slot) n++;
	for (uint32_t i = 0; i < p->noutputs; i++) if (p->outputs[i] == slot) n++;
	return n;
}

static const DLManagedTensorVersioned *slot_tensor(const sk_program *p, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, int32_t slot)
{
	const sk_step *s = &p->steps[slot];

	return s->kind == SK_STEP_PARAM ? params[s->index] : s->kind == SK_STEP_INPUT ? inputs[s->index] : NULL;
}

/* A GroupQueryAttention present key or value written over the very tensor that is its past key or value, which nothing else reads: the operator
 * updates its cache in place (the buffer is shared) and that is how it is meant to be used. */
/* the slot of the past key or value whose buffer the GroupQueryAttention result `slot` (a present key or value) updates, or -1 */
static int32_t gqa_past_slot(const sk_program *p, int32_t slot)
{
	const sk_step *o = &p->steps[slot], *es;
	bo_node nd;
	uint32_t want, pos = 0;

	if (o->kind != SK_STEP_OP || o->op != SKOP_RESULT) return -1;
	es = &p->steps[o->operands[0]];
	if ((es->op != SKOP_EXTERNAL && es->op != SKOP_ATTENTION_KV) || (o->iv[0] != 1 && o->iv[0] != 2)) return -1;
	if (bo_node_of(es, &nd)) {
		if (strcmp(nd.op, "GroupQueryAttention")) return -1;
		want = o->iv[0] == 1 ? 3 : 4;   /* past_key, past_value */
		if (want >= nd.nin || !nd.present[want]) return -1;
		for (uint32_t i = 0; i < want; i++) if (nd.present[i]) pos++;
	} else {
		if (es->op != SKOP_ATTENTION_KV) return -1;
		pos = o->iv[0] == 1 ? 3 : 4;   /* the key cache, the value cache */
	}
	return pos < es->noperands ? es->operands[pos] : -1;
}

static bool gqa_in_place(const sk_program *p, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, int32_t slot, const DLManagedTensorVersioned *dst)
{
	int32_t ps = gqa_past_slot(p, slot);
	const DLManagedTensorVersioned *past;

	if (ps < 0 || consumers(p, ps) != 1) return false;
	past = slot_tensor(p, params, inputs, ps);
	return past && same_tensor(past, dst);
}

/* An OrtValue over the memory of dst, for ONNX Runtime to write a result into, or NULL when the result must be made apart and copied: not contiguous,
 * not the dtype of the result, read-only, or memory that an input or captured tensor also uses (an update in place). */
static OrtValue *direct_value(oplan *pl, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, int32_t slot, const DLManagedTensorVersioned *dst)
{
	const sk_program *p = pl->prog;
	const sk_step *st = &p->steps[slot];
	int64_t count;
	int dev, ot = bo_onnx_type(st->dtype);
	extent dx;
	OrtValue *v = NULL;
	OrtMemoryInfo *mi;

#define DV_NO(why) do { if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "direct output (step %d): %s\n", slot, why); return NULL; } while (0)
	if ((dst->flags & DLPACK_FLAG_BITMASK_READ_ONLY) || dtype_of(dst) != st->dtype || !ot) DV_NO("read-only or another dtype");
	if (!contiguous(&dst->dl_tensor, &count) || count == 0) DV_NO("not contiguous");
	if (st->ndim >= 0) {
		if (st->ndim != dst->dl_tensor.ndim) DV_NO("another rank");
		for (int i = 0; i < st->ndim; i++) if (st->dims[i] >= 0 && st->dims[i] != dst->dl_tensor.shape[i]) DV_NO("another shape");
	}
	if (host_tensor(dst)) dev = -1;
	else if (dst->dl_tensor.device.device_type == kDLCUDA) dev = dst->dl_tensor.device.device_id;
	else return NULL;
	if (dev != pl->dev && !(dev < 0 && pl->dev < 0)) return NULL;
	mi = dev < 0 ? bo_cpu_info : bo_cuda_meminfo(dev);
	if (!mi) return NULL;
	tensor_extent(dst, &dx);
	for (uint32_t i = 0; i < p->nparams + p->ninputs; i++) {
		const DLManagedTensorVersioned *t = i < p->nparams ? params[i] : inputs[i - p->nparams];
		extent ex;

		if (!t) continue;
		if (same_tensor(t, dst)) { if (!gqa_in_place(p, params, inputs, slot, dst)) DV_NO("an input is the destination"); continue; }
		tensor_extent(t, &ex);
		if (ex.lo < dx.hi && dx.lo < ex.hi && !gqa_in_place(p, params, inputs, slot, dst)) DV_NO("overlaps an input");
	}
	if (!bo_check(bo_api->CreateTensorWithDataAsOrtValue(mi, data_of(dst), (size_t)count * bo_dt_size(st->dtype), dst->dl_tensor.shape, (size_t)dst->dl_tensor.ndim, (ONNXTensorElementDataType)ot, &v))) return NULL;
	return v;
}

/* ---- CUDA graphs ----
 * A session made with enable_cuda_graph replays a captured sequence of kernels for runs whose tensors are at the same device addresses with the same
 * shapes as the run it captured. A run is "graph eligible" when all its inputs are device tensors, all its outputs are bound directly (written into
 * device tensors) and nothing needs an extra check output. Such a run gets an id of its own, keyed by a hash of the addresses and shapes, and its
 * I/O binding is kept: the next run with the same signature replays without making an OrtValue or a binding. Every other run is told not to capture. */

static bool hash_tensor(const DLManagedTensorVersioned *t, uint64_t *h)
{
	uint64_t v[4 + 2 * SK_MAX_NDIM];
	int64_t st[SK_MAX_NDIM];
	int n = 0;

	if (!t || host_tensor(t)) return false;
	strides_of(&t->dl_tensor, st);
	v[n++] = (uint64_t)(uintptr_t)data_of(t); v[n++] = (uint64_t)dtype_of(t); v[n++] = (uint64_t)t->dl_tensor.ndim;
	for (int i = 0; i < t->dl_tensor.ndim; i++) { v[n++] = (uint64_t)t->dl_tensor.shape[i]; v[n++] = (uint64_t)st[i]; }
	for (int i = 0; i < n; i++) { *h ^= v[i]; *h *= 1099511628211ULL; *h ^= *h >> 29; }
	return true;
}

static uint64_t graph_sig(oplan *pl, seg *s, const DLManagedTensorVersioned *const *inputs, DLManagedTensorVersioned *const *dst, const sk_scalar *scalars)
{
	const sk_program *p = pl->prog;
	uint64_t h = 1469598103934665603ULL;

	if (!s->graph && getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: the session was made without it\n");
	if (!s->graph || !dst || s->m.nchk) { if (s->graph && getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: not eligible (%s%s)\n", dst ? "" : "no destinations", s->m.nchk ? "extra check outputs" : ""); return 0; }
	for (uint32_t j = 0; j < s->m.nin; j++) {
		const sk_step *st = &p->steps[s->m.in_slot[j]];

		if (st->kind != SK_STEP_INPUT && !(st->kind == SK_STEP_OP && st->op == SKOP_CONSTANT) && getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: input %u is a captured tensor that is not baked into the plan (kind %d): a writable or host-only constant?\n", j, st->kind);
		if (st->kind == SK_STEP_OP && st->op == SKOP_CONSTANT) {   /* a scalar: its value is part of the signature, the cached binding has a device copy of it */
			uint8_t b[16] = {0};
			uint64_t w[2];

			scalar_bytes(st, &scalars[st->index], b);
			memcpy(w, b, 16);
			h ^= w[0]; h *= 1099511628211ULL; h ^= w[1]; h *= 1099511628211ULL; h ^= (uint64_t)st->dtype; h *= 1099511628211ULL;
			continue;
		}
		if (st->kind != SK_STEP_INPUT || !hash_tensor(inputs[st->index], &h)) { if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: not eligible (input %u is %s)\n", j, st->kind != SK_STEP_INPUT ? "not an input" : "in host memory"); return 0; }
	}
	for (uint32_t k = 0; k < s->m.nout; k++) {
		const DLManagedTensorVersioned *t = NULL;

		for (uint32_t j = 0; j < p->noutputs; j++) if (p->outputs[j] == s->m.out_slot[k] && dst[j]) { t = dst[j]; break; }
		if (!hash_tensor(t, &h)) { if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: not eligible (output %u has %s)\n", k, t ? "a destination in host memory" : "no destination"); return 0; }
	}
	return h | 1;
}

/* 1: replayed (done), -1: failed, 0: not a repeat of an earlier run */
static int graph_fast(oplan *pl, const DLManagedTensorVersioned *const *inputs, DLManagedTensorVersioned *const *dst, const sk_scalar *scalars)
{
	seg *s = &pl->segs[0];
	uint64_t sig = graph_sig(pl, s, inputs, dst, scalars);

	if (!sig) { if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: this run is not eligible\n"); return 0; }
	if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: signature %llx, %u kept\n", (unsigned long long)sig, s->ngc);
	for (uint32_t g = 0; g < s->ngc; g++) {
		if (s->gc[g].sig != sig) continue;
		if (!bo_check(bo_api->RunWithBinding(s->session, s->gc[g].ro, s->gc[g].bind)) || !bo_check(bo_api->SynchronizeBoundOutputs(s->gc[g].bind))) return -1;
		return 1;
	}
	return 0;
}

static OrtRunOptions *run_options_graph(int id)
{
	OrtRunOptions *ro = NULL;
	char buf[16];

	snprintf(buf, sizeof buf, "%d", id);
	if (!bo_check(bo_api->CreateRunOptions(&ro))) return NULL;
	if (!bo_check(bo_api->AddRunConfigEntry(ro, "gpu_graph_id", buf))) { bo_api->ReleaseRunOptions(ro); return NULL; }
	return ro;
}

/* Runs a model segment with I/O binding: direct[k] (when not NULL) is bound as output k, the other outputs are allocated by ONNX Runtime on the device
 * of the plan. out[k] gets those (new references), NULL for the direct ones. sig: the graph signature of this run (0: none) */
static bool run_bound(oplan *pl, seg *s, const char **in_names, const OrtValue **in, const char **out_names, uint32_t nall, OrtValue **direct, OrtValue **out, uint64_t sig, void **smem, uint32_t nsmem, bool *smem_kept)
{
	OrtIoBinding *bind = NULL;
	OrtValue **vals = NULL;
	OrtAllocator *al = NULL;
	size_t count = 0;
	bool ok = false, newro = false, stored = false;
	OrtRunOptions *ro = NULL;
	OrtMemoryInfo *mi = pl->dev < 0 ? bo_cpu_info : bo_cuda_meminfo(pl->dev);

	if (!mi || !bo_check(bo_api->CreateIoBinding(s->session, &bind))) return false;
	for (uint32_t j = 0; j < s->m.nin; j++) if (!bo_check(bo_api->BindInput(bind, in_names[j], in[j]))) goto done;
	for (uint32_t k = 0; k < nall; k++) {
		if (direct && k < s->m.nout && direct[k]) { if (!bo_check(bo_api->BindOutput(bind, out_names[k], direct[k]))) goto done; }
		else if (!bo_check(bo_api->BindOutputToDevice(bind, out_names[k], mi))) goto done;
	}
	if (s->graph) {
		bool all_direct = sig && direct && nall == s->m.nout;

		for (uint32_t k = 0; all_direct && k < s->m.nout; k++) if (!direct[k]) { all_direct = false; if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "cuda graph: not captured (output %u is not bound to its destination)\n", k); }
		if (all_direct && s->ngc < 8) {
			if (!(ro = run_options_graph((int)s->ngc + 1))) goto done;
			newro = true;
		} else {
			if (!s->ro_off && !(s->ro_off = run_options_graph(-1))) goto done;
			ro = s->ro_off;
		}
	}
	if (!bo_check(bo_api->RunWithBinding(s->session, ro, bind))) goto done;
	if (pl->dev >= 0 && !bo_check(bo_api->SynchronizeBoundOutputs(bind))) goto done;
	if (!bo_check(bo_api->GetAllocatorWithDefaultOptions(&al)) || !bo_check(bo_api->GetBoundOutputValues(bind, al, &vals, &count))) goto done;
	for (uint32_t k = 0; k < nall && k < count; k++) {
		if (direct && k < s->m.nout && direct[k]) bo_api->ReleaseValue(vals[k]); else out[k] = vals[k];
	}
	ok = true;
	if (newro) {   /* the binding stays with the run options (and their captured graph) for the next run with this signature */
		s->gc[s->ngc].sig = sig; s->gc[s->ngc].bind = bind; s->gc[s->ngc].ro = ro;
		if (nsmem) {
			s->gc[s->ngc].mem = malloc(nsmem * sizeof(void *));
			memcpy(s->gc[s->ngc].mem, smem, nsmem * sizeof(void *));
			s->gc[s->ngc].nmem = nsmem;
			*smem_kept = true;
		}
		s->ngc++;
		stored = true;
	}
done:
	if (vals) al->Free(al, vals);
	if (!stored) { bo_api->ReleaseIoBinding(bind); if (newro && ro) bo_api->ReleaseRunOptions(ro); }
	return ok;
}

/* copies a result (fresh memory) into a destination: libskein's copy (host, or a backend's device copy) */
static bool copy_into(DLManagedTensorVersioned *dst, DLManagedTensorVersioned *src)
{
	return sk_copy(NULL, dst, src) == SK_OK;
}

/* outputs: per program output, a destination (written) or NULL (a new tensor is stored there). Returns SK_E_UNSUPPORTED (nothing done) for runs
 * the reference backend defines. */
static sk_status bo_transfer(void *state, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out);
static sk_status private_copy(const DLManagedTensorVersioned *src, DLManagedTensorVersioned **out);

static sk_status run_plan(oplan *pl, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	const sk_program *p = pl->prog;
	run r;
	bool ok = true, redo = false, any_dst = false;
	uint32_t made = 0;
	DLManagedTensorVersioned **dst = malloc((p->noutputs ? p->noutputs : 1) * sizeof *dst), **slot_dst = NULL, **priv = NULL;
	bool *is_direct = NULL;
	sk_status st;

	for (uint32_t j = 0; j < p->noutputs; j++) { dst[j] = outputs[j]; if (dst[j]) any_dst = true; }
	if (!pl->has_external && any_empty(p, params, inputs)) { free(dst); return SK_E_UNSUPPORTED; }   /* empty tensors: the reference backend defines them */
	if (any_dst && pl->nseg == 1 && !pl->segs[0].external && pl->segs[0].graph) {
		int gf = graph_fast(pl, inputs, dst, scalars);

		if (gf) { free(dst); return gf > 0 ? SK_OK : SK_E_BACKEND; }
	}
	run_init(&r, pl);
	if (any_dst) {
		slot_dst = calloc(p->nsteps ? p->nsteps : 1, sizeof *slot_dst);
		is_direct = calloc(p->nsteps ? p->nsteps : 1, 1);
		for (uint32_t j = 0; j < p->noutputs; j++) if (dst[j]) slot_dst[p->outputs[j]] = dst[j];
	}
	for (uint32_t si = 0; si < pl->nseg && ok; si++) {
		seg *s = &pl->segs[si];

		if (s->external) {
			const sk_step *es = &p->steps[s->ext_step];
			OrtValue **in = malloc((es->noperands ? es->noperands : 1) * sizeof(OrtValue *));
			OrtValue **out = calloc(bo_loaded_nout(s->loaded) ? bo_loaded_nout(s->loaded) : 1, sizeof(OrtValue *));

			for (uint32_t j = 0; j < es->noperands && ok; j++) {
				in[j] = slot_value(&r, params, inputs, scalars, es->operands[j]);
				ok = in[j] != NULL;
			}
			if (ok) ok = bo_loaded_run(s->loaded, in, out);
			for (uint32_t k = 0; k < s->nouts; k++) {
				int32_t sl = s->out_slots[k];

				if (ok && sl >= 0) { r.vals[sl] = out[k]; r.owned[sl] = true; out[k] = NULL; }
			}
			for (uint32_t k = 0; k < bo_loaded_nout(s->loaded); k++) if (out[k]) bo_api->ReleaseValue(out[k]);
			free(in); free(out);
		} else {
			uint32_t nall = s->m.nout + s->m.nchk;
			const char **in_names = malloc((s->m.nin ? s->m.nin : 1) * sizeof(char *));
			const OrtValue **in = malloc((s->m.nin ? s->m.nin : 1) * sizeof(OrtValue *));
			const char **out_names = malloc((nall ? nall : 1) * sizeof(char *));
			OrtValue **out = calloc(nall ? nall : 1, sizeof(OrtValue *));
			OrtValue **direct = NULL;
			OrtValue **privin = calloc(s->m.nout ? s->m.nout : 1, sizeof(OrtValue *));
			bool bound = pl->dev >= 0;

			for (uint32_t j = 0; j < s->m.nin && ok; j++) {
				in_names[j] = s->m.in_name[j];
				in[j] = slot_value(&r, params, inputs, scalars, s->m.in_slot[j]);
				ok = in[j] != NULL;
			}
			for (uint32_t k = 0; k < s->m.nout; k++) out_names[k] = s->m.out_name[k];
			for (uint32_t k = 0; k < s->m.nchk; k++) out_names[s->m.nout + k] = s->m.chk_name[k];
			if (ok && slot_dst) {
				direct = calloc(s->m.nout ? s->m.nout : 1, sizeof(OrtValue *));
				for (uint32_t k = 0; k < s->m.nout; k++) {
					int32_t sl = s->m.out_slot[k];

					if (slot_dst[sl] && (direct[k] = direct_value(pl, params, inputs, sl, slot_dst[sl]))) { is_direct[sl] = true; bound = true; }
				}
			}
			/* a key or value cache of GroupQueryAttention that is not written over its past: ONNX Runtime would write the new rows into a buffer of its
			 * own and leave the other rows undefined, where attention_kv keeps them. The past is copied into a tensor of ours, which the operator then
			 * updates in place (the input and the output are bound to it) */
			for (uint32_t k = 0; k < s->m.nout && ok; k++) {
				int32_t sl = s->m.out_slot[k], ps = gqa_past_slot(p, sl);
				const DLManagedTensorVersioned *past;
				DLManagedTensorVersioned *cp = NULL;
				void *t1 = NULL, *t2 = NULL;
				uint32_t j = 0;

				if (ps < 0 || (direct && direct[k])) continue;
				{   /* one buffer for the past and the present (the cache of a fixed size), as attention_kv and kv_cache="shared" models have it */
					const sk_step *rs = &p->steps[sl], *pst = &p->steps[ps];
					bool same = rs->ndim == pst->ndim && rs->ndim > 0 && rs->dtype == pst->dtype;
					for (int a = 0; same && a < rs->ndim; a++) if (rs->dims[a] < 0 || rs->dims[a] != pst->dims[a]) same = false;
					if (!same) continue;
				}
				for (; j < s->m.nin && s->m.in_slot[j] != ps; j++) {}
				if (j == s->m.nin || !(past = slot_tensor(p, params, inputs, ps))) continue;
				if (private_copy(past, &cp) != SK_OK) { ok = false; break; }
				if (!direct) direct = calloc(s->m.nout ? s->m.nout : 1, sizeof(OrtValue *));
				if (!priv) priv = calloc(p->nsteps ? p->nsteps : 1, sizeof *priv);
				priv[sl] = cp;
				in[j] = privin[k] = bo_value_from_tensor(cp, &t1);
				direct[k] = bo_value_from_tensor(cp, &t2);
				if (!in[j] || !direct[k] || t1 || t2) { ok = bo_fail(SK_E_BACKEND, "GroupQueryAttention: the private copy of a cache cannot be bound"); break; }
				bound = true;
			}
			if (ok) {
				OrtStatus *rs = NULL;

				if (bound) {
					uint64_t gsig = s->graph && !priv ? graph_sig(pl, s, inputs, dst, scalars) : 0;   /* a private copy is at a new address every run: not captured */
					void **smem = NULL;
					OrtValue **dvs = NULL;
					uint32_t nsmem = 0;
					bool kept = false;

					if (gsig) {   /* scalars of a graph run live in device memory of their own, which the kept binding refers to */
						smem = malloc((s->m.nin ? s->m.nin : 1) * sizeof(void *));
						dvs = calloc(s->m.nin ? s->m.nin : 1, sizeof(OrtValue *));
						for (uint32_t j = 0; j < s->m.nin && ok; j++) {
							const sk_step *stp = &p->steps[s->m.in_slot[j]];
							size_t es = bo_dt_size(stp->dtype);
							void *mem;

							if (stp->kind != SK_STEP_OP) continue;
							if (!(mem = bo_cuda_alloc(es, pl->dev))) { ok = false; break; }
							smem[nsmem++] = mem;
							if (!bo_cuda_copy(mem, r.sbuf[s->m.in_slot[j]], es, 1, pl->dev) ||
								!bo_check(bo_api->CreateTensorWithDataAsOrtValue(bo_cuda_meminfo(pl->dev), mem, es, NULL, 0, (ONNXTensorElementDataType)bo_onnx_type(stp->dtype), &dvs[j]))) { ok = false; break; }
							in[j] = dvs[j];
						}
					}
					if (ok) ok = run_bound(pl, s, in_names, in, out_names, nall, direct, out, gsig, smem, nsmem, &kept);
					if (!kept) for (uint32_t q = 0; q < nsmem; q++) bo_cuda_release(smem[q]);
					if (dvs) { for (uint32_t j = 0; j < s->m.nin; j++) if (dvs[j]) bo_api->ReleaseValue(dvs[j]); free(dvs); }
					free(smem);
					if (!ok && direct) {
						/* probably a destination of the wrong shape (a dimension that is only known now): made apart, the copy says what is wrong */
						bool had = false;
						for (uint32_t k = 0; k < s->m.nout; k++) if (direct[k] && !(priv && priv[s->m.out_slot[k]])) { bo_api->ReleaseValue(direct[k]); direct[k] = NULL; if (is_direct) is_direct[s->m.out_slot[k]] = false; had = true; }
						if (had) ok = run_bound(pl, s, in_names, in, out_names, nall, NULL, out, 0, NULL, 0, NULL);
					}
				} else {
					rs = bo_api->Run(s->session, NULL, in_names, in, s->m.nin, out_names, nall, out);
				}
				if (!bound) {
					const char *msg = rs ? bo_api->GetErrorMessage(rs) : "";
					bool oob = strstr(msg, "indices element out of data bounds") != NULL;
					bool empty = strstr(msg, "cannot broadcast on dim") || strstr(msg, "Invalid position of 0") || strstr(msg, "Incompatible dimensions");

					if (rs && (oob || empty) && !pl->has_external) {
						/* the reference backend decides: it accepts a take that selects nothing and operations on empty tensors (ONNX Runtime refuses both), and words the errors */
						bo_api->ReleaseStatus(rs);
						ok = false;
						redo = true;
					} else if (rs && oob) {
						bo_api->ReleaseStatus(rs);
						ok = bo_fail(SK_E_VALUE, "take(): an index is out of bounds");
					} else ok = bo_check(rs);
				}
			}
			if (ok) {
				for (uint32_t k = 0; k < s->m.nchk && ok; k++) {
					void *flag = NULL;

					if (!bo_check(bo_api->GetTensorMutableData(out[s->m.nout + k], &flag))) { ok = false; break; }
					if (pl->dev >= 0) {   /* a flag in device memory */
						bool host = false;

						if (!bo_cuda_copy(&host, flag, 1, 2, pl->dev)) { ok = false; break; }
						if (!host) ok = bo_fail(SK_E_VALUE, "%s", s->m.chk_msg[k]);
					} else if (!*(bool *)flag) {
						ok = bo_fail(SK_E_VALUE, "%s", s->m.chk_msg[k]);
					}
				}
			}
			for (uint32_t k = 0; k < s->m.nout; k++) {
				int32_t sl = s->m.out_slot[k];
				if (priv && priv[sl]) {   /* the private copy holds the result: a value over it for later segments */
					void *tmp = NULL;
					if (out[k]) { bo_api->ReleaseValue(out[k]); out[k] = NULL; }
					if (ok) { r.vals[sl] = bo_value_from_tensor(priv[sl], &tmp); r.owned[sl] = true; }
				} else if (ok && out[k]) { r.vals[sl] = out[k]; r.owned[sl] = true; }
				else if (out[k]) bo_api->ReleaseValue(out[k]);
				if (direct && direct[k]) bo_api->ReleaseValue(direct[k]);
				if (privin[k]) bo_api->ReleaseValue(privin[k]);
			}
			free(privin);
			for (uint32_t k = 0; k < s->m.nchk; k++) if (out[s->m.nout + k]) bo_api->ReleaseValue(out[s->m.nout + k]);
			free(direct);
			free(in_names); free(in); free(out_names); free(out);
		}
	}
	if (ok) {
		for (; made < p->noutputs; made++) {
			int32_t sl = p->outputs[made];
			OrtValue *v = r.vals[sl];
			DLManagedTensorVersioned *t;

			if (dst[made] && is_direct[sl] && slot_dst[sl] == dst[made]) continue;   /* ONNX Runtime wrote it where it belongs */
			if (priv && priv[sl]) {   /* a cache updated in a private copy: copied, or handed over */
				if (dst[made]) { if (!(ok = copy_into(dst[made], priv[sl]))) break; continue; }
				outputs[made] = priv[sl];
				priv[sl] = NULL;
				if (r.vals[sl] && r.owned[sl]) { bo_api->ReleaseValue(r.vals[sl]); }
				r.vals[sl] = NULL; r.owned[sl] = false;
				continue;
			}
			if (!v) { ok = bo_fail(SK_E_INTERNAL, "Internal error: output slot %d was not computed", sl); break; }
			r.vals[sl] = NULL;   /* the DLPack tensor owns it now */
			r.owned[sl] = false;
			if (!(t = bo_tensor_from_value(v))) { ok = false; break; }
			if (dst[made]) {   /* made apart: copied */
				ok = copy_into(dst[made], t);
				t->deleter(t);
				if (!ok) break;
				continue;
			}
			outputs[made] = t;
		}
	}
	if (!ok) for (uint32_t i = 0; i < made && i < p->noutputs; i++) if (!dst[i] && outputs[i]) { outputs[i]->deleter(outputs[i]); outputs[i] = NULL; }
	st = ok ? SK_OK : redo ? SK_E_UNSUPPORTED : sk_last_error()->status != SK_OK ? sk_last_error()->status : SK_E_BACKEND;
	run_free(&r);   /* the values over private copies first, then the copies */
	if (priv) { for (uint32_t i = 0; i < p->nsteps; i++) if (priv[i]) priv[i]->deleter(priv[i]); free(priv); }
	free(slot_dst); free(is_direct); free(dst);
	return st;
}

static sk_status bo_run(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs)
{
	(void)state;
	return run_plan(plan, params, inputs, scalars, outputs);
}

/* ---- asynchronous runs ----
 * Everything is prepared on the calling thread (the ORT values of the inputs and of the destinations), the run goes to ONNX Runtime's RunAsync (a thread
 * of its own session pool; a detached thread running Run() where the session has no pool), and the completion callback wraps the results and completes
 * the run. Runs this does not cover (several segments, empty tensors, extra checks, CUDA graphs) are declined: libskein runs them synchronously.
 * A run that fails asks libskein to run it again synchronously (complete with SK_E_UNSUPPORTED): that path words the errors. */

typedef struct actx {
	run r;
	oplan *pl;
	seg *s;
	const char **in_names, **out_names;
	const OrtValue **in;
	OrtValue **outv, **direct;
	uint32_t nout;
	DLManagedTensorVersioned **outputs;   /* libskein's slots (destinations or NULL) */
	bool *is_direct;
	OrtRunOptions *ro;
	sk_completion *done;
	pthread_t th;
	bool cancelled;       /* cancel() asked ONNX Runtime to stop (under inflight_lock) */
	struct actx *next;
} actx;

/* the runs in flight, for cancel(): an entry is removed (under the lock) before the run completes, so cancel never touches a finished run */
static pthread_mutex_t inflight_lock = PTHREAD_MUTEX_INITIALIZER;
static actx *inflight;

static void actx_free(actx *a)
{
	for (uint32_t k = 0; k < a->nout; k++) if (a->outv && a->outv[k]) bo_api->ReleaseValue(a->outv[k]);   /* the direct ones included */
	free(a->direct);
	run_free(&a->r);
	free(a->is_direct);
	if (a->ro) bo_api->ReleaseRunOptions(a->ro);
	free(a->in_names); free(a->in); free(a->out_names); free(a->outv);
	free(a);
}

static void async_done(actx *a, OrtStatus *st)
{
	const sk_program *p = a->pl->prog;
	sk_completion *done = a->done;
	sk_status status = SK_OK;
	bool cancelled;

	pthread_mutex_lock(&inflight_lock);
	for (actx **q = &inflight; *q; q = &(*q)->next) if (*q == a) { *q = a->next; break; }
	cancelled = a->cancelled;
	pthread_mutex_unlock(&inflight_lock);
	if (st) {
		bo_api->ReleaseStatus(st);
		/* cancelled: ONNX Runtime stopped where it was; otherwise run again synchronously: that path words the error (or hands the run to the reference backend) */
		status = cancelled ? SK_E_CANCELLED : SK_E_UNSUPPORTED;
	} else {
		for (uint32_t k = 0; k < a->nout; k++) {
			int32_t sl = a->s->m.out_slot[k];

			if (a->direct && a->direct[k]) a->is_direct[sl] = true;
			else { a->r.vals[sl] = a->outv[k]; a->r.owned[sl] = true; a->outv[k] = NULL; }
		}
		for (uint32_t made = 0; made < p->noutputs && status == SK_OK; made++) {
			int32_t sl = p->outputs[made];
			OrtValue *v = a->r.vals[sl];
			DLManagedTensorVersioned *t;

			if (a->outputs[made] && a->is_direct && a->is_direct[sl]) continue;
			if (!v) { status = SK_E_UNSUPPORTED; break; }
			a->r.vals[sl] = NULL;
			a->r.owned[sl] = false;
			if (!(t = bo_tensor_from_value(v))) { status = SK_E_UNSUPPORTED; break; }
			if (a->outputs[made]) { bool c = copy_into(a->outputs[made], t); t->deleter(t); if (!c) status = SK_E_UNSUPPORTED; }
			else a->outputs[made] = t;
		}
		if (status != SK_OK) {   /* release what was made: libskein takes nothing */
			for (uint32_t made = 0; made < p->noutputs; made++) {
				int32_t sl = p->outputs[made];
				if (a->outputs[made] && !(a->is_direct && a->is_direct[sl]) && bo_is_ours(a->outputs[made])) { a->outputs[made]->deleter(a->outputs[made]); a->outputs[made] = NULL; }
			}
		}
	}
	actx_free(a);
	if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "async run %p completes: %s\n", (void *)done, status == SK_OK ? "ok" : status == SK_E_CANCELLED ? "cancelled" : "run again synchronously");
	bo_host->complete(done, status, status == SK_OK ? NULL : status == SK_E_CANCELLED ? "The computation was cancelled" : "ONNX Runtime failed asynchronously");
}

static void async_cb(void *ud, OrtValue **outputs, size_t n, OrtStatusPtr st)
{
	(void)outputs; (void)n;
	async_done(ud, st);
}

static void *async_thread(void *ud)
{
	actx *a = ud;

	async_done(a, bo_api->Run(a->s->session, a->ro, a->in_names, a->in, a->s->m.nin, a->out_names, a->nout, a->outv));
	return NULL;
}

static void bo_cancel(void *state, void *plan, sk_completion *done)
{
	(void)state; (void)plan;
	pthread_mutex_lock(&inflight_lock);
	for (actx *a = inflight; a; a = a->next) {
		if (a->done == done && a->ro) { OrtStatus *st = bo_api->RunOptionsSetTerminate(a->ro); if (st) bo_api->ReleaseStatus(st); a->cancelled = true; }
	}
	pthread_mutex_unlock(&inflight_lock);
}

static sk_status bo_run_async(void *state, void *plan, const DLManagedTensorVersioned *const *params, const DLManagedTensorVersioned *const *inputs, const sk_scalar *scalars, DLManagedTensorVersioned **outputs, sk_completion *done)
{
	oplan *pl = plan;
	const sk_program *p = pl->prog;
	seg *s;
	actx *a;
	bool ok = true;
	OrtStatus *st;

	(void)state;
	if (pl->nseg != 1 || pl->segs[0].external || pl->segs[0].m.nchk || pl->segs[0].graph || any_empty(p, params, inputs)) return SK_E_UNSUPPORTED;
	s = &pl->segs[0];
	a = calloc(1, sizeof *a);
	a->pl = pl; a->s = s; a->done = done; a->outputs = outputs; a->nout = s->m.nout;
	run_init(&a->r, pl);
	a->in_names = malloc((s->m.nin ? s->m.nin : 1) * sizeof(char *));
	a->in = malloc((s->m.nin ? s->m.nin : 1) * sizeof(OrtValue *));
	a->out_names = malloc((a->nout ? a->nout : 1) * sizeof(char *));
	a->outv = calloc(a->nout ? a->nout : 1, sizeof(OrtValue *));
	for (uint32_t j = 0; j < s->m.nin && ok; j++) {
		a->in_names[j] = s->m.in_name[j];
		a->in[j] = slot_value(&a->r, params, inputs, scalars, s->m.in_slot[j]);
		ok = a->in[j] != NULL;
	}
	for (uint32_t k = 0; k < a->nout; k++) a->out_names[k] = s->m.out_name[k];
	if (ok) {
		bool any = false;

		for (uint32_t j = 0; j < p->noutputs; j++) if (outputs[j]) any = true;
		if (any) {
			a->is_direct = calloc(p->nsteps ? p->nsteps : 1, 1);
			a->direct = calloc(a->nout ? a->nout : 1, sizeof(OrtValue *));
			for (uint32_t k = 0; k < a->nout; k++) {
				int32_t sl = s->m.out_slot[k];
				DLManagedTensorVersioned *d = NULL;

				for (uint32_t j = 0; j < p->noutputs; j++) if (p->outputs[j] == sl && outputs[j]) d = outputs[j];
				if (d && (a->direct[k] = direct_value(pl, params, inputs, sl, d))) a->outv[k] = a->direct[k];
			}
		}
		for (uint32_t k = 0; k < a->nout; k++)   /* a GroupQueryAttention cache that is not written over its past: the synchronous path copies it first */
			if (gqa_past_slot(p, s->m.out_slot[k]) >= 0 && !(a->direct && a->direct[k])) { actx_free(a); return SK_E_UNSUPPORTED; }
	}
	if (ok && !bo_check(bo_api->CreateRunOptions(&a->ro))) ok = false;
	if (!ok) { actx_free(a); return sk_last_error()->status != SK_OK ? sk_last_error()->status : SK_E_BACKEND; }
	pthread_mutex_lock(&inflight_lock);
	a->next = inflight;
	inflight = a;
	pthread_mutex_unlock(&inflight_lock);
	st = bo_api->RunAsync(s->session, a->ro, a->in_names, a->in, s->m.nin, a->out_names, a->nout, a->outv, async_cb, a);
	if (st) {   /* no thread pool in this session (or not supported): a thread of ours runs it */
		pthread_attr_t at;

		bo_api->ReleaseStatus(st);
		pthread_attr_init(&at);
		pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
		if (pthread_create(&a->th, &at, async_thread, a) != 0) {
			pthread_attr_destroy(&at);
			pthread_mutex_lock(&inflight_lock);
			for (actx **q = &inflight; *q; q = &(*q)->next) if (*q == a) { *q = a->next; break; }
			pthread_mutex_unlock(&inflight_lock);
			actx_free(a);
			return bo_host->fail(SK_E_BACKEND, "Cannot start a thread for the asynchronous run");
		}
		pthread_attr_destroy(&at);
	}
	return SK_OK;
}

static bool bo_supports(void *state, const sk_program *p, char *why, size_t whylen)
{
	char w[200];

	(void)state;
	for (uint32_t i = 0; i < p->nsteps; i++) {
		if (!bo_step_supported(p, i, w, sizeof w)) {
			if (getenv("SKEIN_ONNXRUNTIME_DEBUG")) fprintf(stderr, "bo-unsupported: %s\n", w);
			if (why && whylen) snprintf(why, whylen, "%s", w);
			return false;
		}
	}
	return true;
}

/* ---- devices and transfers ---- */

static sk_backend_device devices[17];
static char device_names[17][16], device_phys[17][40];
static size_t ndevices;

static sk_status bo_memory_in_use(void *state, const char *device, uint64_t *used, uint64_t *total)
{
	(void)state;
	if (strncmp(device, "cuda:", 5) || !bo_cuda_mem_used(atoi(device + 5), used, total)) return SK_E_UNSUPPORTED;
	return SK_OK;
}

static sk_status bo_devices(void *state, const sk_backend_device **out, size_t *count)
{
	(void)state;
	*out = devices;
	*count = ndevices;
	return SK_OK;
}

typedef struct { DLManagedTensorVersioned m; int64_t shape[SK_MAX_NDIM], strides[SK_MAX_NDIM]; void *mem; bool cuda; } moved;
static void moved_deleter(DLManagedTensorVersioned *m)
{
	moved *t = m->manager_ctx;
	if (t->cuda) bo_cuda_release(t->mem); else free(t->mem);
	free(t);
}

/* bytes from the lowest to the highest element (the layout of the tensor is kept) and where element 0 is in them */
static size_t span_of(const DLManagedTensorVersioned *t, int64_t *lo_bytes)
{
	extent x;

	tensor_extent(t, &x);
	*lo_bytes = (int64_t)(data_of(t) - x.lo);
	return (size_t)(x.hi - x.lo);
}

static sk_status bo_transfer(void *state, const DLManagedTensorVersioned *src, const char *dst_device, DLManagedTensorVersioned **out)
{
	int64_t off;
	size_t len;
	moved *t;
	bool upload = strncmp(dst_device, "cuda:", 5) == 0;
	int did = upload ? atoi(dst_device + 5) : -1;
	int sdev = src->dl_tensor.device.device_type == kDLCUDA ? src->dl_tensor.device.device_id : -1;

	(void)state;
	if (!upload && (strcmp(dst_device, "cpu") || sdev < 0)) return SK_E_UNSUPPORTED;   /* downloads: CUDA memory (the runtime shares the primary context) */
	if (upload && !host_tensor(src) && sdev < 0) return bo_host->fail(SK_E_UNSUPPORTED, "The tensor must be on host memory (or on a CUDA device) to be copied to CUDA");   /* libskein then moves it through host memory */
	len = span_of(src, &off);
	t = calloc(1, sizeof *t);
	t->m = *src;
	for (int i = 0; i < src->dl_tensor.ndim; i++) t->shape[i] = src->dl_tensor.shape[i];
	{
		int64_t st[SK_MAX_NDIM];
		strides_of(&src->dl_tensor, st);
		for (int i = 0; i < src->dl_tensor.ndim; i++) t->strides[i] = st[i];
	}
	if (upload) {
		if (!(t->mem = bo_cuda_alloc(len ? len : 1, did))) { free(t); return SK_E_DEVICE; }
		t->cuda = true;
		if (len && !bo_cuda_copy(t->mem, data_of(src) - off, len, sdev < 0 ? 1 : 3, did)) { bo_cuda_release(t->mem); free(t); return SK_E_DEVICE; }
		t->m.dl_tensor.device.device_type = kDLCUDA;
		t->m.dl_tensor.device.device_id = did;
	} else {
		t->mem = malloc(len ? len : 1);
		if (len && !bo_cuda_copy(t->mem, data_of(src) - off, len, 2, sdev)) { free(t->mem); free(t); return SK_E_DEVICE; }
		t->m.dl_tensor.device.device_type = kDLCPU;
		t->m.dl_tensor.device.device_id = 0;
	}
	t->m.flags = 0;
	t->m.dl_tensor.data = t->mem;
	t->m.dl_tensor.byte_offset = (uint64_t)off;
	t->m.dl_tensor.shape = t->shape;
	t->m.dl_tensor.strides = t->strides;
	t->m.manager_ctx = t;
	t->m.deleter = moved_deleter;
	*out = &t->m;
	return SK_OK;
}

/* a copy of src in memory of its own on the same device (host memory, or the same CUDA device) */
static sk_status private_copy(const DLManagedTensorVersioned *src, DLManagedTensorVersioned **out)
{
	char devn[24];

	if (!host_tensor(src)) {
		snprintf(devn, sizeof devn, "cuda:%d", (int)src->dl_tensor.device.device_id);
		return bo_transfer(NULL, src, devn, out);
	}
	{
		int64_t off, st[SK_MAX_NDIM];
		size_t len = span_of(src, &off);
		moved *t = calloc(1, sizeof *t);

		t->m = *src;
		strides_of(&src->dl_tensor, st);
		for (int i = 0; i < src->dl_tensor.ndim; i++) { t->shape[i] = src->dl_tensor.shape[i]; t->strides[i] = st[i]; }
		t->mem = malloc(len ? len : 1);
		if (len) memcpy(t->mem, data_of(src) - off, len);
		t->m.flags = 0;
		t->m.dl_tensor.data = t->mem;
		t->m.dl_tensor.byte_offset = (uint64_t)off;
		t->m.dl_tensor.shape = t->shape;
		t->m.dl_tensor.strides = t->strides;
		t->m.manager_ctx = t;
		t->m.deleter = moved_deleter;
		*out = &t->m;
		return SK_OK;
	}
}

/* copies between host and CUDA memory (contiguous tensors) */
static sk_status bo_copy(void *state, DLManagedTensorVersioned *dst, const DLManagedTensorVersioned *src)
{
	int dd = dst->dl_tensor.device.device_type == kDLCUDA ? dst->dl_tensor.device.device_id : -1;
	int sd = src->dl_tensor.device.device_type == kDLCUDA ? src->dl_tensor.device.device_id : -1;
	int64_t nd_, ns_;
	size_t es;

	(void)state;
	if (dd < 0 && sd < 0) return SK_E_UNSUPPORTED;
	if ((dd < 0 && !host_tensor(dst)) || (sd < 0 && !host_tensor(src))) return SK_E_UNSUPPORTED;
	if (dtype_of(dst) != dtype_of(src)) return bo_host->fail(SK_E_VALUE, "The tensors have different dtypes");
	if (dst->dl_tensor.ndim != src->dl_tensor.ndim) return bo_host->fail(SK_E_VALUE, "The source does not have the shape of the tensor to write it to");
	for (int i = 0; i < dst->dl_tensor.ndim; i++) if (dst->dl_tensor.shape[i] != src->dl_tensor.shape[i]) return bo_host->fail(SK_E_VALUE, "The source does not have the shape of the tensor to write it to");
	if (dst->flags & DLPACK_FLAG_BITMASK_READ_ONLY) return bo_host->fail(SK_E_STATE, "The destination cannot be written: the buffer of the tensor is read-only");
	if (!contiguous(&dst->dl_tensor, &nd_)) return bo_host->fail(SK_E_VALUE, "A tensor on a CUDA device must be contiguous to be written");
	if (!contiguous(&src->dl_tensor, &ns_)) return bo_host->fail(SK_E_VALUE, "A copy to or from a CUDA device needs a contiguous source");
	if (dd >= 0 && sd >= 0 && dd != sd) return bo_host->fail(SK_E_DEVICE, "The tensors are on different CUDA devices");
	es = bo_dt_size(dtype_of(dst));
	if (nd_ == 0) return SK_OK;
	return bo_cuda_copy(data_of(dst), data_of(src), (size_t)nd_ * es, dd >= 0 ? (sd >= 0 ? 3 : 1) : 2, dd >= 0 ? dd : sd) ? SK_OK : SK_E_DEVICE;
}

static void bo_shutdown(void *state)
{
	(void)state;
	bo_backend_shutdown();
}

/* the named operations the translation runs whole (or fuses), and the external nodes of ONNX models: the ONNX writer's claims */
static bool bo_claims(void *state, const sk_program *p, uint32_t step, char *why, size_t whylen)
{
	(void)state;
	if (bo_host->struct_size < offsetof(sk_host_api, onnx_claims) + sizeof bo_host->onnx_claims || !bo_host->onnx_claims) return false;
	if (!p->fused_kernels && p->steps[step].op == SKOP_ATTENTION_KV) { if (why && whylen) snprintf(why, whylen, "fused kernels off (priority 'accurate'): GroupQueryAttention's kernel is not used"); return false; }
	return bo_host->onnx_claims(p, step, why, whylen);
}

sk_status bo_register(sk_register_backend_fn reg)
{
	sk_backend b;

	if (!bo_api) return SK_OK;   /* no library: no backend (the plugin's own API says why) */
	{
		OrtStatus *st = bo_api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &bo_cpu_info);
		if (st) { bo_api->ReleaseStatus(st); bo_cpu_info = NULL; return SK_OK; }
	}
	devices[0] = (sk_backend_device){ "cpu", "host", kDLCPU, 0, 0, true };
	ndevices = 1;
	{   /* the CUDA devices, when the build of the library has the CUDA provider and the runtime sees a GPU */
		char **provs = NULL;
		int np = 0;
		bool has = false;
		OrtStatus *gst = bo_api->GetAvailableProviders(&provs, &np);

		if (gst) bo_api->ReleaseStatus(gst);
		else if (provs) {
			for (int i = 0; i < np; i++) if (!strcmp(provs[i], "CUDAExecutionProvider")) has = true;
			OrtStatus *ist = bo_api->ReleaseAvailableProviders(provs, np);
			if (ist) bo_api->ReleaseStatus(ist);
		}
		if (has) {
			int nd = bo_cuda_device_count() < 16 ? bo_cuda_device_count() : 16;

			for (int i = 0; i < nd; i++) {
				uint64_t total = 0;
				char uuid[33];

				snprintf(device_names[1 + i], sizeof device_names[1 + i], "cuda:%d", i);
				if (bo_cuda_device_info(i, &total, uuid)) snprintf(device_phys[1 + i], sizeof device_phys[1 + i], "%s", uuid);
				else snprintf(device_phys[1 + i], sizeof device_phys[1 + i], "cuda:%d", i);
				devices[1 + i] = (sk_backend_device){ device_names[1 + i], device_phys[1 + i], kDLCUDA, i, total, false };
			}
			ndevices = 1 + (size_t)nd;
		}
	}
	memset(&b, 0, sizeof b);
	b.struct_size = sizeof b;
	b.name = "onnxruntime";
	b.priority = 10;
	b.flags = SK_BACKEND_CONST_PARAMS | SK_BACKEND_SPECIALIZE_SYMBOLIC;
	b.devices = bo_devices;
	b.supports = bo_supports;
	b.compile = bo_compile;
	b.free_plan = plan_free;
	b.run = bo_run;
	b.run_async = bo_run_async;
	b.cancel = bo_cancel;
	b.transfer = bo_transfer;
	b.copy = bo_copy;
	b.shutdown = bo_shutdown;
	b.memory_in_use = bo_memory_in_use;
	b.claims = bo_claims;
	return reg(&b);
}

void bo_backend_shutdown(void)
{
	bo_cuda_shutdown();
	if (bo_cpu_info) bo_api->ReleaseMemoryInfo(bo_cpu_info);
	bo_cpu_info = NULL;
}
