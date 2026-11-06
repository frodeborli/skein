/* Custom operators of the onnxruntime backend, in the operator domain "skein" (added to every session): kernels for named operations (and fusions of them) that ONNX
 * Runtime has none for. On the CUDA execution provider they are CUDA kernels compiled at build time (kernels/, embedded as a fatbin) and
 * launched through the CUDA driver API on ONNX Runtime's stream (so they are captured by its CUDA graphs); on the CPU provider, C loops with
 * the same arithmetic.
 *
 * skein.GatedDeltaRuleStepF16 / F32 (T = Float16 / Float32): the named operation gated_delta_rule for one token with the fusion around it (the gates, the gated norm), one decode step of the gated
 * delta rule, optionally with the gated RMSNorm of its output (kernels/gdr.cu says the arithmetic). Inputs: q, k [B, Hk, dk] T, v [B, Hv, dv]
 * T, g, beta [B, Hv] Float32 (with raw = 1: a and b, the gates computed by the kernel, Float32 or both Float16), the state [B, Hv, dk, dv] Float32, the norm weight [dv]
 * Float32, z [B, Hv, dv] T, A_log and dt_bias [Hv] Float32 (used with raw = 1). Outputs: y [B, Hv, dv] T and the new state. Attributes: scale,
 * eps (float), l2, gated, raw (int).
 *
 * skein.CausalConv1dUpdateF16 / F32: the named operation causal_conv1d for one token: x [B, C], the state [B, C, K-1], the taps [C, K] (all T); outputs y [B, C]
 * and the new state. Attribute act (int: 1 silu).
 *
 * skein.RmsNormF16 / F32 and skein.AddRmsNormF16 / F32: the named operation rms_norm, and the fusion of an add with it: x [..., D] T, (AddRmsNorm: the residual r, same
 * shape) the weight [D] Float32; outputs y (AddRmsNorm: and the sum x + r). Attributes eps (float), offset (int: the weight is 1 + w).
 *
 * skein.MatMulNBitsSwiGLUF16: the fusion silu(matmul_nbits(x, Wg)) * matmul_nbits(x, Wu) for one token, silu(x Wg^T) * (x Wu^T) with 4-bit weights: x [.., K] Float16 (one row),
 * per projection the operands of com.microsoft MatMulNBits (B UInt8 [N, K/block, block/2], scales Float16 [N, K/block], zero points UInt8
 * [N, K/block/2] or absent), gate first; output [.., N] Float16. Attributes K, N, block_size (32, 64 or 128). The products are MatMulNBits's bit
 * for bit (kernels/gdr.cu). CUDA only: the writer uses it where the session has the CUDA kernels (sk_onnx_job.cuda_kernels).
 *
 * skein.MatMulNBitsM1F16: com.microsoft MatMulNBits for one row of Float16, for one to four weights that share the input (several matmul_nbits of the same
 * x), bit for bit, in one launch: x, then B, scales, zero points (or absent) per weight; one output per weight. Attributes K, block_size, Ns (the N of each
 * weight, each a multiple of 8). CUDA only, like MatMulNBitsSwiGLU. */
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
#define NFN 20
static const char *fn_names[NFN] = { "gdr_step_f16_f16", "gdr_step_f16_f32", "gdr_step_f32_f16", "gdr_step_f32_f32", "conv_update_f16", "conv_update_f32", "rms_rows_f16", "rms_rows_f32",
	"swiglu_nbits_b32_z0", "swiglu_nbits_b32_z1", "swiglu_nbits_b64_z0", "swiglu_nbits_b64_z1", "swiglu_nbits_b128_z0", "swiglu_nbits_b128_z1",
	"mnb_m1_b32_z0", "mnb_m1_b32_z1", "mnb_m1_b64_z0", "mnb_m1_b64_z1", "mnb_m1_b128_z0", "mnb_m1_b128_z1" };
static struct { void *ctx; void *fn[NFN]; } mods[16];
static int nmods;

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
				for (int i = 0; i < NFN; i++) if (p_module_fn(&mods[m].fn[i], mod, fn_names[i]) != 0) mods[m].fn[i] = NULL;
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
enum { OP_GDR, OP_CONV, OP_RMS, OP_ADDRMS, OP_SWIGLU, OP_MNB, NOPS };
typedef struct { const OrtApi *api; float scale, eps; int64_t l2, gated, raw, act, offset, K, N, bs, Ns[4]; int np, f16, cuda, kind; } gdr_k;
typedef struct { OrtCustomOp op; int f16, cuda, kind; } gdr_op;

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
	int64_t B, int64_t Hk, int64_t Hv, int64_t dk, int64_t dv, const float *alog, const float *dtb)
{
#define LD(p, i) (kk->f16 ? h2f(((const uint16_t *)(p))[i]) : ((const float *)(p))[i])
	float *qs = malloc(sizeof(float) * (size_t)(2 * dk + dv)), *ks = qs + dk, *o = ks + dk;
	for (int64_t bh = 0; bh < B * Hv; bh++) {
		int64_t b = bh / Hv, h = bh % Hv, hk = h / (Hv / Hk), qk = (b * Hk + hk) * dk;
		float sq = 0, sk = 0;
		for (int64_t i = 0; i < dk; i++) { qs[i] = LD(q, qk + i); ks[i] = LD(k, qk + i); sq += qs[i] * qs[i]; sk += ks[i] * ks[i]; }
		float fq = kk->l2 ? 1.0f / sqrtf(sq + 1e-6f) * kk->scale : kk->scale, fk = kk->l2 ? 1.0f / sqrtf(sk + 1e-6f) : 1.0f;
		for (int64_t i = 0; i < dk; i++) { qs[i] *= fq; ks[i] *= fk; }
		float decay, bt, ss = 0;
		if (kk->raw) {
			float x = g[bh] + dtb[h], sp = fmaxf(x, 0.0f) + logf(1.0f + expf(-fabsf(x)));
			decay = expf(-expf(alog[h]) * sp);
			bt = h2f(f2h(1.0f / (1.0f + expf(-beta[bh]))));
		} else { decay = expf(g[bh]); bt = beta[bh]; }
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

static OrtStatus *conv_compute(gdr_k *kk, OrtKernelContext *ctx);
static OrtStatus *rms_compute(gdr_k *kk, OrtKernelContext *ctx);
static OrtStatus *swiglu_compute(gdr_k *kk, OrtKernelContext *ctx);
static OrtStatus *mnb_compute(gdr_k *kk, OrtKernelContext *ctx);

static OrtStatus *gdr_compute(void *kernel, OrtKernelContext *ctx)
{
	gdr_k *kk = kernel;
	if (kk->kind == OP_CONV) return conv_compute(kk, ctx);
	if (kk->kind == OP_SWIGLU) return swiglu_compute(kk, ctx);
	if (kk->kind == OP_MNB) return mnb_compute(kk, ctx);
	if (kk->kind == OP_RMS || kk->kind == OP_ADDRMS) return rms_compute(kk, ctx);
	const OrtApi *api = kk->api;
	const OrtValue *in[10];
	const void *d[10];
	int64_t qd[3], vd[3], sd[4];
	OrtTensorTypeAndShapeInfo *ti;
	OrtValue *yv, *sv;
	void *y, *so;
	OrtStatus *st;

	for (int i = 0; i < 10; i++) {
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
	int gh = 0;   /* the gates (raw: a and b) in Float16: read as they are, no Cast before the operator */
	for (int t = 3; t <= 4; t++) {
		ONNXTensorElementDataType et;
		if ((st = api->GetTensorTypeAndShape(in[t], &ti))) return st;
		st = api->GetTensorElementType(ti, &et);
		api->ReleaseTensorTypeAndShapeInfo(ti);
		if (st) return st;
		if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) gh |= t == 3 ? 1 : 2;
		else if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) return api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: the gates are Float32 or Float16");
	}
	if (gh && (gh != 3 || !kk->raw)) return api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: Float16 gates only as the raw a and b, both");
	if (!kk->cuda) {
		const float *ga = d[3], *gb = d[4];
		float *tmp = NULL;
		if (gh) {
			int64_t n = vd[0] * vd[1];
			tmp = malloc(sizeof(float) * (size_t)(2 * n));
			for (int64_t i = 0; i < n; i++) { tmp[i] = h2f(((const uint16_t *)d[3])[i]); tmp[n + i] = h2f(((const uint16_t *)d[4])[i]); }
			ga = tmp; gb = tmp + n;
		}
		cpu_step(kk, d[0], d[1], d[2], ga, gb, d[5], so, d[6], d[7], y, qd[0], qd[1], vd[1], qd[2], vd[2], d[8], d[9]);
		free(tmp);
		return NULL;
	}
	{
		void *stream = NULL, *fn = cuda_fn(kk->f16 ? 0 : 3);
		int Hk = (int)qd[1], Hv = (int)vd[1], dk = (int)qd[2], dv = (int)vd[2];
		int l2 = (int)kk->l2, gated = (int)kk->gated, raw = (int)kk->raw;
		float scale = kk->scale, eps = kk->eps;
		unsigned block = (unsigned)((dv + 31) / 32 * 32);
		void *args[] = { (void *)&d[0], (void *)&d[1], (void *)&d[2], (void *)&d[3], (void *)&d[4], (void *)&d[5], &so, (void *)&d[6], (void *)&d[7], &y, &Hk, &Hv, &dk, &dv, &scale, &eps, &l2, &gated, (void *)&d[8], (void *)&d[9], &raw, &gh };

		if (!fn) return api->CreateStatus(ORT_FAIL, "GatedDeltaRuleStep: the CUDA kernels are not available (the plugin was built without nvcc, or no CUDA context)");
		if (dv > 1024) return api->CreateStatus(ORT_INVALID_ARGUMENT, "GatedDeltaRuleStep: the value head dimension is above 1024");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		CUres lr = p_launch(fn, (unsigned)(vd[0] * Hv), 1, 1, block, 1, 1, (unsigned)((2 * dk + 32) * sizeof(float)), stream, args, NULL);
		if (lr != 0) return api->CreateStatus(ORT_FAIL, "GatedDeltaRuleStep: the CUDA kernel could not be launched");
	}
	return NULL;
}

static OrtStatus *conv_compute(gdr_k *kk, OrtKernelContext *ctx)
{
	const OrtApi *api = kk->api;
	const OrtValue *in[3];
	const void *d[3];
	int64_t xd[2], sd[3];
	OrtTensorTypeAndShapeInfo *ti;
	OrtValue *yv, *sv;
	void *y, *so;
	OrtStatus *st;

	for (int i = 0; i < 3; i++) {
		if ((st = api->KernelContext_GetInput(ctx, (size_t)i, &in[i]))) return st;
		if ((st = api->GetTensorData(in[i], (const void **)&d[i]))) return st;
	}
	for (int t = 0; t < 2; t++) {
		size_t have = 0, want = t ? 3 : 2;
		if ((st = api->GetTensorTypeAndShape(in[t], &ti))) return st;
		if ((st = api->GetDimensionsCount(ti, &have)) || have != want || (st = api->GetDimensions(ti, t ? sd : xd, want))) {
			api->ReleaseTensorTypeAndShapeInfo(ti);
			return st ? st : api->CreateStatus(ORT_INVALID_ARGUMENT, "CausalConv1dUpdate: x has rank 2, the state rank 3");
		}
		api->ReleaseTensorTypeAndShapeInfo(ti);
	}
	if (sd[0] != xd[0] || sd[1] != xd[1]) return api->CreateStatus(ORT_INVALID_ARGUMENT, "CausalConv1dUpdate: the shapes of x and the state do not agree");
	if ((st = api->KernelContext_GetOutput(ctx, 0, xd, 2, &yv)) || (st = api->KernelContext_GetOutput(ctx, 1, sd, 3, &sv))) return st;
	if ((st = api->GetTensorMutableData(yv, &y)) || (st = api->GetTensorMutableData(sv, &so))) return st;
	int B = (int)xd[0], C = (int)xd[1], K = (int)sd[2] + 1, act = (int)kk->act;
	if (!kk->cuda) {
#define RD(p, i) (kk->f16 ? h2f(((const uint16_t *)(p))[i]) : ((const float *)(p))[i])
#define RN(v) (kk->f16 ? h2f(f2h(v)) : (v))
		for (int i = 0; i < B * C; i++) {
			int c = i % C;
			float acc = 0;
			for (int j = 0; j < K; j++) {
				float inp = j < K - 1 ? RD(d[1], (size_t)i * (K - 1) + j) : RD(d[0], i);
				float p = RN(RD(d[2], (size_t)c * K + j) * inp);
				acc = j == 0 ? p : RN(acc + p);
				if (j > 0) { if (kk->f16) ((uint16_t *)so)[(size_t)i * (K - 1) + j - 1] = f2h(inp); else ((float *)so)[(size_t)i * (K - 1) + j - 1] = inp; }
			}
			if (act) {   /* as ONNX Runtime's QuickGelu in T (kernels/gdr.cu) */
				float sg;
				if (acc >= 0) { float e = RN(expf(-acc)); sg = RN(1.0f / RN(1.0f + e)); }
				else { float e = RN(expf(acc)); sg = RN(1.0f - RN(1.0f / RN(1.0f + e))); }
				acc = RN(acc * sg);
			}
			if (kk->f16) ((uint16_t *)y)[i] = f2h(acc); else ((float *)y)[i] = acc;
		}
#undef RD
#undef RN
		return NULL;
	}
	{
		void *stream = NULL, *fn = cuda_fn(kk->f16 ? 4 : 5);
		void *args[] = { (void *)&d[0], (void *)&d[1], (void *)&d[2], &y, &so, &B, &C, &K, &act };
		unsigned n = (unsigned)(B * C), blk = 256;

		if (!fn) return api->CreateStatus(ORT_FAIL, "CausalConv1dUpdate: the CUDA kernels are not available");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		if (p_launch(fn, (n + blk - 1) / blk, 1, 1, blk, 1, 1, 0, stream, args, NULL) != 0) return api->CreateStatus(ORT_FAIL, "CausalConv1dUpdate: the CUDA kernel could not be launched");
	}
	return NULL;
}

static OrtStatus *rms_compute(gdr_k *kk, OrtKernelContext *ctx)
{
	const OrtApi *api = kk->api;
	int add = kk->kind == OP_ADDRMS, nin = add ? 3 : 2;
	const OrtValue *in[3];
	const void *d[3];
	int64_t dims[8];
	size_t nd = 0;
	OrtTensorTypeAndShapeInfo *ti;
	OrtValue *yv, *sv = NULL;
	void *y, *sum = NULL;
	OrtStatus *st;

	for (int i = 0; i < nin; i++) {
		if ((st = api->KernelContext_GetInput(ctx, (size_t)i, &in[i]))) return st;
		if ((st = api->GetTensorData(in[i], (const void **)&d[i]))) return st;
	}
	if ((st = api->GetTensorTypeAndShape(in[0], &ti))) return st;
	if ((st = api->GetDimensionsCount(ti, &nd)) || nd < 1 || nd > 8 || (st = api->GetDimensions(ti, dims, nd))) { api->ReleaseTensorTypeAndShapeInfo(ti); return st ? st : api->CreateStatus(ORT_INVALID_ARGUMENT, "RmsNorm: rank 1 to 8"); }
	api->ReleaseTensorTypeAndShapeInfo(ti);
	int64_t D = dims[nd - 1], rows = 1;
	for (size_t a = 0; a + 1 < nd; a++) rows *= dims[a];
	if ((st = api->KernelContext_GetOutput(ctx, 0, dims, nd, &yv)) || (st = api->GetTensorMutableData(yv, &y))) return st;
	if (add && ((st = api->KernelContext_GetOutput(ctx, 1, dims, nd, &sv)) || (st = api->GetTensorMutableData(sv, &sum)))) return st;
	const void *x = d[0], *r = add ? d[1] : NULL;
	const float *w = d[add ? 2 : 1];
	if (!kk->cuda) {
#define RD(p, i) (kk->f16 ? h2f(((const uint16_t *)(p))[i]) : ((const float *)(p))[i])
#define RN(v) (kk->f16 ? h2f(f2h(v)) : (v))
#define WR(p, i, v) do { if (kk->f16) ((uint16_t *)(p))[i] = f2h(v); else ((float *)(p))[i] = (v); } while (0)
		for (int64_t row = 0; row < rows; row++) {
			int64_t b = row * D;
			float ss = 0;
			for (int64_t i = 0; i < D; i++) { float v = RD(x, b + i); if (r) { v = RN(v + RD(r, b + i)); WR(sum, b + i, v); } ss += v * v; }
			float inv = 1.0f / sqrtf(ss / (float)D + kk->eps);
			for (int64_t i = 0; i < D; i++) { float v = r ? RD(sum, b + i) : RD(x, b + i); float g = kk->offset ? 1.0f + w[i] : w[i]; WR(y, b + i, g * v * inv); }
		}
#undef RD
#undef RN
#undef WR
		return NULL;
	}
	{
		void *stream = NULL, *fn = cuda_fn(kk->f16 ? 6 : 7);
		int R = (int)rows, DD = (int)D, off = (int)kk->offset;
		float eps = kk->eps;
		void *args[] = { (void *)&x, (void *)&r, (void *)&w, &y, &sum, &R, &DD, &eps, &off };
		unsigned blk = DD >= 1024 ? 1024 : (unsigned)((DD + 31) / 32 * 32);

		if (!fn) return api->CreateStatus(ORT_FAIL, "RmsNorm: the CUDA kernels are not available");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		if (p_launch(fn, (unsigned)R, 1, 1, blk, 1, 1, 32 * sizeof(float), stream, args, NULL) != 0) return api->CreateStatus(ORT_FAIL, "RmsNorm: the CUDA kernel could not be launched");
	}
	return NULL;
}

static OrtStatus *swiglu_compute(gdr_k *kk, OrtKernelContext *ctx)
{
	const OrtApi *api = kk->api;
	const OrtValue *in[7] = { 0 };
	const void *d[7] = { 0 };
	int64_t dims[8], rows = 1;
	size_t nd = 0;
	OrtTensorTypeAndShapeInfo *ti;
	OrtValue *yv;
	void *y;
	OrtStatus *st;
	size_t nin = 0;

	if (!kk->f16) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: Float16 only");
	if ((st = api->KernelContext_GetInputCount(ctx, &nin))) return st;
	for (size_t i = 0; i < 7 && i < nin; i++) {
		if ((st = api->KernelContext_GetInput(ctx, i, &in[i]))) return st;
		if (in[i] && (st = api->GetTensorData(in[i], &d[i]))) return st;
	}
	if (!d[0] || !d[1] || !d[2] || !d[4] || !d[5] || !d[3] != !d[6]) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: x, the weights and scales of both projections, and zero points for both or neither");
	if ((st = api->GetTensorTypeAndShape(in[0], &ti))) return st;
	if ((st = api->GetDimensionsCount(ti, &nd)) || nd < 1 || nd > 8 || (st = api->GetDimensions(ti, dims, nd))) { api->ReleaseTensorTypeAndShapeInfo(ti); return st ? st : api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: x of rank 1 to 8"); }
	api->ReleaseTensorTypeAndShapeInfo(ti);
	for (size_t a = 0; a + 1 < nd; a++) rows *= dims[a];
	if (rows != 1 || dims[nd - 1] != kk->K || kk->K % 8 || kk->N % 4) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: one row of K features, N a multiple of 4");
	dims[nd - 1] = kk->N;
	if ((st = api->KernelContext_GetOutput(ctx, 0, dims, nd, &yv)) || (st = api->GetTensorMutableData(yv, &y))) return st;
	if (!kk->cuda) return api->CreateStatus(ORT_NOT_IMPLEMENTED, "MatMulNBitsSwiGLU: CUDA only");
	{
		int which = 8 + (kk->bs == 32 ? 0 : kk->bs == 64 ? 2 : 4) + (d[3] ? 1 : 0), N = (int)kk->N, K = (int)kk->K;
		int nb = (K + (int)kk->bs - 1) / (int)kk->bs;
		void *stream = NULL, *fn = cuda_fn(which);
		void *args[] = { &y, (void *)&d[0], (void *)&d[1], (void *)&d[2], (void *)&d[3], (void *)&d[4], (void *)&d[5], (void *)&d[6], &N, &K };
		unsigned smem = (unsigned)(4 * (2 * nb * 2 + 4 * ((nb + 1) / 2)));   /* kernels/gdr.cu two_rows_smem() */

		if ((kk->bs != 32 && kk->bs != 64 && kk->bs != 128) || nb > 512) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: block_size 32, 64 or 128, at most 512 blocks in K");
		if (!fn) return api->CreateStatus(ORT_FAIL, "MatMulNBitsSwiGLU: the CUDA kernels are not available");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		if (p_launch(fn, (unsigned)(N / 4), 1, 1, 32, 4, 1, smem, stream, args, NULL) != 0) return api->CreateStatus(ORT_FAIL, "MatMulNBitsSwiGLU: the CUDA kernel could not be launched");
	}
	return NULL;
}

/* the kernel's parameters (kernels/gdr.cu struct mnb_args) */
typedef struct { const void *a; const void *b[4]; const void *s[4]; const void *z[4]; void *y[4]; int off[5]; int np, k; } mnb_args;

static OrtStatus *mnb_compute(gdr_k *kk, OrtKernelContext *ctx)
{
	const OrtApi *api = kk->api;
	const OrtValue *v;
	const void *d[13] = { 0 };
	int64_t dims[8], rows = 1;
	size_t nd = 0, nin = 0;
	OrtTensorTypeAndShapeInfo *ti;
	OrtStatus *st;
	mnb_args A;

	if (!kk->cuda || !kk->f16) return api->CreateStatus(ORT_NOT_IMPLEMENTED, "MatMulNBitsM1: CUDA and Float16 only");
	if ((st = api->KernelContext_GetInputCount(ctx, &nin))) return st;
	if (nin < 1 + 3 * (size_t)kk->np - 1) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: x and three inputs per weight");
	for (size_t i = 0; i < nin && i < 13; i++) {
		if ((st = api->KernelContext_GetInput(ctx, i, &v))) return st;
		if (v && (st = api->GetTensorData(v, &d[i]))) return st;
		if (i == 0) {
			if ((st = api->GetTensorTypeAndShape(v, &ti))) return st;
			if ((st = api->GetDimensionsCount(ti, &nd)) || nd < 1 || nd > 8 || (st = api->GetDimensions(ti, dims, nd))) { api->ReleaseTensorTypeAndShapeInfo(ti); return st ? st : api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: x of rank 1 to 8"); }
			api->ReleaseTensorTypeAndShapeInfo(ti);
		}
	}
	for (size_t a = 0; a + 1 < nd; a++) rows *= dims[a];
	if (rows != 1 || dims[nd - 1] != kk->K) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: one row of K features");
	memset(&A, 0, sizeof A);
	A.a = d[0]; A.np = kk->np; A.k = (int)kk->K;
	for (int p = 0; p < kk->np; p++) {
		OrtValue *yv;
		dims[nd - 1] = kk->Ns[p];
		if (!d[1 + 3 * p] || !d[2 + 3 * p] || !d[3 + 3 * p] != !d[3]) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: B and scales of every weight, zero points for all or none");
		if ((st = api->KernelContext_GetOutput(ctx, (size_t)p, dims, nd, &yv)) || (st = api->GetTensorMutableData(yv, &A.y[p]))) return st;
		A.b[p] = d[1 + 3 * p]; A.s[p] = d[2 + 3 * p]; A.z[p] = d[3 + 3 * p];
		A.off[p + 1] = A.off[p] + (int)kk->Ns[p];
	}
	{
		int nb = (int)((kk->K + kk->bs - 1) / kk->bs);
		void *stream = NULL, *fn = cuda_fn(14 + (kk->bs == 32 ? 0 : kk->bs == 64 ? 2 : 4) + (d[3] ? 1 : 0));
		void *args[] = { &A };
		unsigned smem = (unsigned)(4 * (2 * nb * 2 + 4 * ((nb + 1) / 2))), blocks = (unsigned)((A.off[A.np] / 2 + 3) / 4);

		if (nb > 512) return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: at most 512 blocks in K");
		if (!fn) return api->CreateStatus(ORT_FAIL, "MatMulNBitsM1: the CUDA kernels are not available");
		if ((st = api->KernelContext_GetGPUComputeStream(ctx, &stream))) return st;
		if (p_launch(fn, blocks, 1, 1, 32, 4, 1, smem, stream, args, NULL) != 0) return api->CreateStatus(ORT_FAIL, "MatMulNBitsM1: the CUDA kernel could not be launched");
	}
	return NULL;
}

static OrtStatus *gdr_create(const OrtCustomOp *op, const OrtApi *api, const OrtKernelInfo *info, void **kernel)
{
	const gdr_op *g = (const gdr_op *)op;
	gdr_k *kk = calloc(1, sizeof *kk);
	OrtStatus *st;

	kk->api = api; kk->f16 = g->f16; kk->cuda = g->cuda; kk->kind = g->kind;
	if (g->kind == OP_CONV) {
		if ((st = api->KernelInfoGetAttribute_int64(info, "act", &kk->act))) { free(kk); return st; }
	} else if (g->kind == OP_SWIGLU) {
		if ((st = api->KernelInfoGetAttribute_int64(info, "K", &kk->K)) || (st = api->KernelInfoGetAttribute_int64(info, "N", &kk->N))
			|| (st = api->KernelInfoGetAttribute_int64(info, "block_size", &kk->bs))) { free(kk); return st; }
		if (kk->bs < 16 || kk->K % kk->bs) { free(kk); return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsSwiGLU: K must be a multiple of block_size"); }
	} else if (g->kind == OP_MNB) {
		size_t cnt = 4;
		if ((st = api->KernelInfoGetAttribute_int64(info, "K", &kk->K)) || (st = api->KernelInfoGetAttribute_int64(info, "block_size", &kk->bs))
			|| (st = api->KernelInfoGetAttributeArray_int64(info, "Ns", kk->Ns, &cnt))) { free(kk); return st; }
		kk->np = (int)cnt;
		if (cnt < 1 || cnt > 4 || (kk->bs != 32 && kk->bs != 64 && kk->bs != 128) || kk->K % kk->bs || kk->K % 8) { free(kk); return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: one to four weights, block_size 32, 64 or 128 dividing K"); }
		for (size_t p = 0; p < cnt; p++) if (kk->Ns[p] % 8 || kk->Ns[p] < 8) { free(kk); return api->CreateStatus(ORT_INVALID_ARGUMENT, "MatMulNBitsM1: every N a multiple of 8"); }
	} else if (g->kind == OP_RMS || g->kind == OP_ADDRMS) {
		if ((st = api->KernelInfoGetAttribute_float(info, "eps", &kk->eps)) || (st = api->KernelInfoGetAttribute_int64(info, "offset", &kk->offset))) { free(kk); return st; }
	} else if ((st = api->KernelInfoGetAttribute_float(info, "scale", &kk->scale)) || (st = api->KernelInfoGetAttribute_float(info, "eps", &kk->eps))
		|| (st = api->KernelInfoGetAttribute_int64(info, "l2", &kk->l2)) || (st = api->KernelInfoGetAttribute_int64(info, "gated", &kk->gated))
		|| (st = api->KernelInfoGetAttribute_int64(info, "raw", &kk->raw))) { free(kk); return st; }
	*kernel = kk;
	return NULL;
}
static void gdr_destroy(void *k) { free(k); }
static const char *gdr_name(const OrtCustomOp *op)
{
	const gdr_op *g = (const gdr_op *)op;
	if (g->kind == OP_CONV) return g->f16 ? "CausalConv1dUpdateF16" : "CausalConv1dUpdateF32";
	if (g->kind == OP_RMS) return g->f16 ? "RmsNormF16" : "RmsNormF32";
	if (g->kind == OP_ADDRMS) return g->f16 ? "AddRmsNormF16" : "AddRmsNormF32";
	if (g->kind == OP_SWIGLU) return g->f16 ? "MatMulNBitsSwiGLUF16" : "MatMulNBitsSwiGLUF32";
	if (g->kind == OP_MNB) return g->f16 ? "MatMulNBitsM1F16" : "MatMulNBitsM1F32";
	return g->f16 ? "GatedDeltaRuleStepF16" : "GatedDeltaRuleStepF32";
}
static const char *gdr_ep(const OrtCustomOp *op) { return ((const gdr_op *)op)->cuda ? "CUDAExecutionProvider" : "CPUExecutionProvider"; }
static ONNXTensorElementDataType gdr_tt(const gdr_op *g) { return g->f16 ? ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static ONNXTensorElementDataType gdr_in(const OrtCustomOp *op, size_t i)
{
	const gdr_op *g = (const gdr_op *)op;
	if (g->kind == OP_CONV) return gdr_tt(g);
	if (g->kind == OP_RMS) return i == 0 ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
	if (g->kind == OP_ADDRMS) return i <= 1 ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
	if (g->kind == OP_SWIGLU) return i == 0 || i == 2 || i == 5 ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
	if (g->kind == OP_MNB) return i % 3 == 2 || i == 0 ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
	if (i == 3 || i == 4) return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;   /* Float32, or Float16 raw gates */
	return i <= 2 || i == 7 ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
}
static size_t gdr_nin(const OrtCustomOp *op) { int k = ((const gdr_op *)op)->kind; return k == OP_CONV ? 3 : k == OP_RMS ? 2 : k == OP_ADDRMS ? 3 : k == OP_SWIGLU ? 7 : k == OP_MNB ? 13 : 10; }
static ONNXTensorElementDataType gdr_out(const OrtCustomOp *op, size_t i) { const gdr_op *g = (const gdr_op *)op; return i == 0 || g->kind != OP_GDR ? gdr_tt(g) : ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT; }
static size_t gdr_nout(const OrtCustomOp *op) { int k = ((const gdr_op *)op)->kind; return k == OP_RMS || k == OP_SWIGLU ? 1 : k == OP_MNB ? 4 : 2; }
static OrtCustomOpInputOutputCharacteristic gdr_inchar(const OrtCustomOp *op, size_t i)
{
	int k = ((const gdr_op *)op)->kind;
	return (k == OP_SWIGLU && (i == 3 || i == 6)) || (k == OP_MNB && i >= 3) ? INPUT_OUTPUT_OPTIONAL : INPUT_OUTPUT_REQUIRED;
}
static OrtCustomOpInputOutputCharacteristic gdr_outchar(const OrtCustomOp *op, size_t i) { return ((const gdr_op *)op)->kind == OP_MNB && i >= 1 ? INPUT_OUTPUT_OPTIONAL : INPUT_OUTPUT_REQUIRED; }
static OrtMemType gdr_mem(const OrtCustomOp *op, size_t i) { (void)op; (void)i; return OrtMemTypeDefault; }
static int gdr_one(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_vmin(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_start(const OrtCustomOp *op) { (void)op; return 1; }
static int gdr_end(const OrtCustomOp *op) { (void)op; return 2147483647; }

static gdr_op gdr_ops[4 * NOPS];
static OrtCustomOpDomain *domain;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void make_domain(void)
{
	if (bo_api->CreateCustomOpDomain("skein", &domain)) { domain = NULL; return; }
	for (int i = 0; i < 4 * NOPS; i++) {
		gdr_op *g = &gdr_ops[i];
		memset(g, 0, sizeof *g);
		g->f16 = i & 1; g->cuda = (i >> 1) & 1; g->kind = i >> 2;
		g->op.version = (uint32_t)(bo_api_version < ORT_API_VERSION ? bo_api_version : ORT_API_VERSION);
		g->op.GetName = gdr_name; g->op.GetExecutionProviderType = gdr_ep;
		g->op.GetInputType = gdr_in; g->op.GetInputTypeCount = gdr_nin; g->op.GetOutputType = gdr_out; g->op.GetOutputTypeCount = gdr_nout;
		g->op.KernelDestroy = gdr_destroy; g->op.GetInputCharacteristic = gdr_inchar; g->op.GetOutputCharacteristic = gdr_outchar;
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
