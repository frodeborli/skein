/* Custom operators of the onnxruntime backend, in the operator domain "skein" (added to every session): kernels for named composites that ONNX
 * Runtime has none for. On the CUDA execution provider they are CUDA kernels compiled at build time (kernels/, embedded as a fatbin) and
 * launched through the CUDA driver API on ONNX Runtime's stream (so they are captured by its CUDA graphs); on the CPU provider, C loops with
 * the same arithmetic.
 *
 * skein.GatedDeltaRuleStepF16 / F32 (T = Float16 / Float32): the composite gated_delta_rule_step of skein-std, one decode step of the gated
 * delta rule, optionally with the gated RMSNorm of its output (kernels/gdr.cu says the arithmetic). Inputs: q, k [B, Hk, dk] T, v [B, Hv, dv]
 * T, g, beta [B, Hv] Float32, the state [B, Hv, dk, dv] Float32, the norm weight [dv] Float32, z [B, Hv, dv] T. Outputs: y [B, Hv, dv] T and
 * the new state. Attributes: scale, eps (float), l2, gated (int). */
#include "bo.h"
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>

#ifdef SKEIN_ORT_KERNELS
extern const unsigned char skein_ort_kernels_fatbin[];
extern const unsigned long skein_ort_kernels_fatbin_size;
#endif

/* ---- the CUDA driver API (loaded with dlopen like everything else of CUDA) ---- */
typedef int CUres;
static void *drv;
static CUres (*p_ctx_current)(void **), (*p_module_load)(void **, const void *), (*p_module_fn)(void **, void *, const char *);
static CUres (*p_launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **);
static pthread_mutex_t mod_lock = PTHREAD_MUTEX_INITIALIZER;
static struct { void *ctx; void *fn[4]; } mods[16];
static int nmods;
static const char *gdr_names[4] = { "gdr_step_f16_f16", "gdr_step_f16_f32", "gdr_step_f32_f16", "gdr_step_f32_f32" };

static bool driver(void)
{
	if (drv) return true;
	if (!(drv = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL))) return false;
	*(void **)&p_ctx_current = dlsym(drv, "cuCtxGetCurrent");
	*(void **)&p_module_load = dlsym(drv, "cuModuleLoadData");
	*(void **)&p_module_fn = dlsym(drv, "cuModuleGetFunction");
	*(void **)&p_launch = dlsym(drv, "cuLaunchKernel");
	return p_ctx_current && p_module_load && p_module_fn && p_launch;
}

/* the kernel `which` in the current context (the module is loaded once per context) */
static void *cuda_fn(int which)
{
#ifdef SKEIN_ORT_KERNELS
	void *ctx = NULL, *fn = NULL;

	pthread_mutex_lock(&mod_lock);
	if (driver() && p_ctx_current(&ctx) == 0 && ctx) {
		int m;
		for (m = 0; m < nmods && mods[m].ctx != ctx; m++) {}
		if (m == nmods && nmods < 16) {
			void *mod = NULL;
			if (p_module_load(&mod, skein_ort_kernels_fatbin) == 0) {
				mods[m].ctx = ctx;
				for (int i = 0; i < 4; i++) if (p_module_fn(&mods[m].fn[i], mod, gdr_names[i]) != 0) mods[m].fn[i] = NULL;
				nmods++;
			}
		}
		if (m < nmods) fn = mods[m].fn[which];
	}
	pthread_mutex_unlock(&mod_lock);
	return fn;
#else
	(void)which;
	return NULL;
#endif
}

/* ---- GatedDeltaRuleStep ---- */
typedef struct { const OrtApi *api; float scale, eps; int64_t l2, gated; int f16, cuda; } gdr_k;
typedef struct { OrtCustomOp op; int f16, cuda; } gdr_op;

static float h2f(uint16_t h)
{
	uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
	if (e == 0) { if (!m) f = s; else { e = 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3ff; f = s | ((e + 112) << 23) | (m << 13); } }
	else if (e == 31) f = s | 0x7f800000 | (m << 13);
	else f = s | ((e + 112) << 23) | (m << 13);
	float r; memcpy(&r, &f, 4); return r;
}
static uint16_t f2h(float x)   /* round to nearest even */
{
	uint32_t f; memcpy(&f, &x, 4);
	uint32_t s = (f >> 16) & 0x8000, a = f & 0x7fffffff;
	if (a >= 0x7f800000) return (uint16_t)(s | 0x7c00 | (a > 0x7f800000 ? 0x200 : 0));
	if (a >= 0x477ff000) return (uint16_t)(s | 0x7c00);
	if (a < 0x38800000) { int sh = 113 - (int)(a >> 23); if (sh > 24) return (uint16_t)s; uint32_t m = (a & 0x7fffff) | 0x800000; uint32_t r = m >> (sh + 13), rem = m & ((1u << (sh + 13)) - 1), half = 1u << (sh + 12); if (rem > half || (rem == half && (r & 1))) r++; return (uint16_t)(s | r); }
	uint32_t r = ((a - 0x38000000) >> 13), rem = a & 0x1fff; if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) r++; return (uint16_t)(s | r);
}

static void cpu_step(const gdr_k *kk, const void *q, const void *k, const void *v, const float *g, const float *beta, const float *S, float *So, const float *w, const void *z, void *y,
	int64_t B, int64_t Hk, int64_t Hv, int64_t dk, int64_t dv)
{
#define LD(p, i) (kk->f16 ? h2f(((const uint16_t *)(p))[i]) : ((const float *)(p))[i])
	float *qs = malloc(sizeof(float) * (size_t)(2 * dk + dv)), *ks = qs + dk, *o = ks + dk;
	for (int64_t bh = 0; bh < B * Hv; bh++) {
		int64_t b = bh / Hv, h = bh % Hv, hk = h / (Hv / Hk), qk = (b * Hk + hk) * dk;
		float sq = 0, sk = 0;
		for (int64_t i = 0; i < dk; i++) { qs[i] = LD(q, qk + i); ks[i] = LD(k, qk + i); sq += qs[i] * qs[i]; sk += ks[i] * ks[i]; }
		float fq = kk->l2 ? 1.0f / sqrtf(sq + 1e-6f) * kk->scale : kk->scale, fk = kk->l2 ? 1.0f / sqrtf(sk + 1e-6f) : 1.0f;
		for (int64_t i = 0; i < dk; i++) { qs[i] *= fq; ks[i] *= fk; }
		float decay = expf(g[bh]), bt = beta[bh], ss = 0;
		const float *s = S + bh * dk * dv;
		float *so = So + bh * dk * dv;
		for (int64_t j = 0; j < dv; j++) {
			float mem = 0, oo = 0;
			for (int64_t i = 0; i < dk; i++) mem += (s[i * dv + j] * decay) * ks[i];
			float delta = (LD(v, bh * dv + j) - mem) * bt;
			for (int64_t i = 0; i < dk; i++) { float n = s[i * dv + j] * decay + ks[i] * delta; so[i * dv + j] = n; oo += n * qs[i]; }
			o[j] = oo; ss += oo * oo;
		}
		for (int64_t j = 0; j < dv; j++) {
			float r = o[j];
			if (kk->gated) { float zz = LD(z, bh * dv + j); r = r * (1.0f / sqrtf(ss / (float)dv + kk->eps)) * w[j] * (zz / (1.0f + expf(-zz))); }
			if (kk->f16) ((uint16_t *)y)[bh * dv + j] = f2h(r); else ((float *)y)[bh * dv + j] = r;
		}
	}
	free(qs);
#undef LD
}

static OrtStatus *gdr_compute(void *kernel, OrtKernelContext *ctx)
{
	gdr_k *kk = kernel;
	const OrtApi *api = kk->api;
	const OrtValue *in[8];
	const void *d[8];
	int64_t qd[3], vd[3], sd[4];
	OrtTensorTypeAndShapeInfo *ti;
	OrtValue *yv, *sv;
	void *y, *so;
	OrtStatus *st;

	for (int i = 0; i < 8; i++) {
		if ((st = api->KernelContext_GetInput(ctx, (size_t)i, &in[i]))) return st;
		if ((st = api->GetTensorData(in[i], (const void **)&d[i]))) return st;
	}
	{
		int idx[3] = { 0, 2, 5 };
		int64_t *dst[3] = { qd, vd, sd };
		size_t nd[3] = { 3, 3, 4 };
		for (int t = 0; t < 3; t++) {
			size_t have = 0;
			if ((st = api->GetTensorTypeAndShape(in[idx[t]], &ti))) return st;
			if ((st = api->GetDimensionsCount(ti, &have)) || have != nd[t] || (st = api->GetDimensions(ti, dst[t], nd[t]))) {
				api->ReleaseTensorTypeAndShapeInfo(ti);
				return st ? st : api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: q, k and v have rank 3, the state rank 4");
			}
			api->ReleaseTensorTypeAndShapeInfo(ti);
		}
	}
	if (qd[0] != vd[0] || vd[1] % qd[1] || sd[1] != vd[1] || sd[2] != qd[2] || sd[3] != vd[2]) return api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: the shapes of q, v and the state do not agree");
	if ((st = api->KernelContext_GetOutput(ctx, 0, vd, 3, &yv))) return st;
	if ((st = api->KernelContext_GetOutput(ctx, 1, sd, 4, &sv))) return st;
	if ((st = api->GetTensorMutableData(yv, &y)) || (st = api->GetTensorMutableData(sv, &so))) return st;
	if (!kk->cuda) {
		cpu_step(kk, d[0], d[1], d[2], d[3], d[4], d[5], so, d[6], d[7], y, qd[0], qd[1], vd[1], qd[2], vd[2]);
		return NULL;
	}
	{
		void *stream = NULL, *fn = cuda_fn(kk->f16 ? 0 : 3);
		int Hk = (int)qd[1], Hv = (int)vd[1], dk = (int)qd[2], dv = (int)vd[2];
		int l2 = (int)kk->l2, gated = (int)kk->gated;
		float scale = kk->scale, eps = kk->eps;
		unsigned block = (unsigned)((dv + 31) / 32 * 32);
		void *args[] = { (void *)&d[0], (void *)&d[1], (void *)&d[2], (void *)&d[3], (void *)&d[4], (void *)&d[5], &so, (void *)&d[6], (void *)&d[7], &y, &Hk, &Hv, &dk, &dv, &scale, &eps, &l2, &gated };

		if (!fn) return api->CreateStatus(ORT_FAIL, "GatedDeltaRuleStep: the CUDA kernels are not available (the plugin was built without nvcc, or no CUDA context)");
		if (dv > 1024) return api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: the value head dimension is above 1024");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		CUres lr = p_launch(fn, (unsigned)(vd[0] * Hv), 1, 1, block, 1, 1, (unsigned)((2 * dk + 32) * sizeof(float)), stream, args, NULL);
		if (lr != 0) return api->CreateStatus(ORT_FAIL, "GatedDeltaRuleStep: the CUDA kernel could not be launched");
	}
	return NULL;
}

static OrtStatus *gdr_create(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel)
{
	const gdr_op *g = (const gdr_op *)op;
	gdr_k *kk = calloc(1, sizeof *kk);
	OrtStatus *st;

	kk->api = api; kk->f16 = g->f16; kk->cuda = g->cuda;
	if ((st = api->KernelInfoGetAttribute_float(info, "scale", &kk->scale)) || (st = api->KernelInfoGetAttribute_float(info, "eps", &kk->eps))
		|| (st = api->KernelInfoGetAttribute_int64(info, "l2", &kk->l2)) || (st = api->KernelInfoGetAttribute_int64(info, "gated", &kk->gated))) { free(kk); return st; }
	*kernel = kk;
	return NULL;
}
static void gdr_destroy(void *k) { free(k); }
static const char *gdr_name(const OrtCustomOp *op) { return ((const gdr_op *)op)->f16 ? "GatedDeltaRuleStepF16" : "GatedDeltaRuleStepF32"; }
static const char *gdr_ep(const OrtCustomOp *op) { return ((const gdr_op *)op)->cuda ? "CUDAExecutionProvider" : "CPUExecutionProvider"; }
static ONNXTensorElementDataType gdr_tt(const gdr_op *g) { return g->f16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static ONNXTensorElementDataType gdr_in(const OrtCustomOp *op, size_t i) { return i <= 2 || i == 7 ? gdr_tt((const gdr_op *)op) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static size_t gdr_nin(const OrtCustomOp *op) { (void)op; return 8; }
static ONNXTensorElementDataType gdr_out(const OrtCustomOp *op, size_t i) { return i == 0 ? gdr_tt((const gdr_op *)op) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static size_t gdr_nout(const OrtCustomOp *op) { (void)op; return 2; }
static OrtCustomOpInputOutputCharacteristic gdr_char(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return INPUT_OUTPUT_REQUIRED; }
static OrtMemType gdr_mem(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return OrtMemTypeDefault; }
static int gdr_one(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_vmin(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_start(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_end(const OrtCustomOp *op) { (void)op; return 2147483647; }

static gdr_op gdr_ops[4];
static OrtCustomOpDomain *domain;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void make_domain(void)
{
	if (bo_api->CreateCustomOpDomain("skein", &domain)) { domain = NULL; return; }
	for (int i = 0; i < 4; i++) {
		gdr_op *g = &gdr_ops[i];
		memset(g, 0, sizeof *g);
		g->f16 = i & 1; g->cuda = i >> 1;
		g->op.version = (uint32_t)(bo_api_version < ORT_API_VERSION ? bo_api_version : ORT_API_VERSION);
		g->op.GetName = gdr_name; g->op.GetExecutionProviderType = gdr_ep;
		g->op.GetInputType = gdr_in; g->op.GetInputTypeCount = gdr_nin; g->op.GetOutputType = gdr_out; g->op.GetOutputTypeCount = gdr_nout;
		g->op.KernelDestroy = gdr_destroy; g->op.GetInputCharacteristic = gdr_char; g->op.GetOutputCharacteristic = gdr_char;
		g->op.GetInputMemoryType = gdr_mem; g->op.GetVariadicInputMinArity = gdr_vmin; g->op.GetVariadicInputHomogeneity = gdr_one;
		g->op.GetVariadicOutputMinArity = gdr_vmin; g->op.GetVariadicOutputHomogeneity = gdr_one;
		g->op.CreateKernelV2 = gdr_create; g->op.KernelComputeV2 = gdr_compute; g->op.GetStartVersion = gdr_start; g->op.GetEndVersion = gdr_end;
		if (bo_api->CustomOpDomain_Add(domain, &g->op)) { domain = NULL; return; }
	}
}

/* the domain "skein" for a session's options (false: not available; the models do not use it then) */
bool bo_add_ops(OrtSessionOptions *so)
{
	pthread_once(&once, make_domain);
	return domain && bo_check(bo_api->AddCustomOpDomain(so, domain));
}

/* whether the CUDA kernels were built in */
bool bo_have_cuda_ops(void)
{
#ifdef SKEIN_ORT_KERNELS
	return true;
#else
	return false;
#endif
}
