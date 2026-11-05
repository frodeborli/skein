// The gated delta rule, one decode step (the named composite gated_delta_rule_step of skein-std), as one CUDA kernel: compiled to a fatbin at
// build time, embedded in the onnxruntime plugin and launched on ONNX Runtime's stream by the custom op skein.GatedDeltaRuleStep (ops.c).
//
// Per batch b and value head h (one block), per value column j (one thread): with q, k of key head h / (Hv / Hk), l2-normalised (eps 1e-6 inside the
// root) and q scaled,
//   S = S * exp(g);  mem_j = sum_i S[i, j] k_i;  delta_j = (v_j - mem_j) * beta;  S[i, j] += k_i delta_j;  o_j = sum_i S[i, j] q_i
// all in Float32, the state [B, Hv, dk, dv] Float32; with gated: y_j = o_j * rsqrt(mean_j o^2 + eps) * w_j * silu(z_j), in the dtype of y; else y = o.
#include <cuda_fp16.h>

template <typename T> __device__ __forceinline__ float ld(const T *p, size_t i);
template <> __device__ __forceinline__ float ld<float>(const float *p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ float ld<__half>(const __half *p, size_t i) { return __half2float(p[i]); }
template <typename T> __device__ __forceinline__ void st(T *p, size_t i, float v);
template <> __device__ __forceinline__ void st<float>(float *p, size_t i, float v) { p[i] = v; }
template <> __device__ __forceinline__ void st<__half>(__half *p, size_t i, float v) { p[i] = __float2half_rn(v); }

// the sum of v over the block (blockDim.x a multiple of 32, at most 1024); red: 32 floats of shared memory
__device__ float block_sum(float v, float *red)
{
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	int w = threadIdx.x >> 5, l = threadIdx.x & 31;
	__syncthreads();
	if (l == 0) red[w] = v;
	__syncthreads();
	int nw = blockDim.x >> 5;
	v = l < nw ? red[l] : 0.0f;
	for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
	return v;
}

template <typename T, typename TZ>
__device__ void gdr_step(const T *q, const T *k, const T *v, const float *g, const float *beta, const float *S, float *So, const float *w, const TZ *z, T *y,
	int Hk, int Hv, int dk, int dv, float scale, float eps, int l2, int gated)
{
	extern __shared__ float sh[];
	float *qs = sh, *ks = sh + dk, *red = sh + 2 * dk;
	int bh = blockIdx.x, b = bh / Hv, h = bh % Hv, hk = h / (Hv / Hk), j = threadIdx.x;
	size_t qk = ((size_t)b * Hk + hk) * dk;
	float sq = 0.0f, sk = 0.0f;

	for (int i = threadIdx.x; i < dk; i += blockDim.x) {
		float a = ld(q, qk + i), c = ld(k, qk + i);
		qs[i] = a; ks[i] = c; sq += a * a; sk += c * c;
	}
	sq = block_sum(sq, red);
	sk = block_sum(sk, red);
	float fq = l2 ? rsqrtf(sq + 1e-6f) * scale : scale, fk = l2 ? rsqrtf(sk + 1e-6f) : 1.0f;
	for (int i = threadIdx.x; i < dk; i += blockDim.x) { qs[i] *= fq; ks[i] *= fk; }
	__syncthreads();
	float o = 0.0f;
	if (j < dv) {
		float decay = expf(g[bh]), bt = beta[bh], mem = 0.0f;
		const float *s = S + (size_t)bh * dk * dv + j;
		float *so = So + (size_t)bh * dk * dv + j;
		for (int i = 0; i < dk; i++) mem += (s[(size_t)i * dv] * decay) * ks[i];
		float delta = (ld(v, (size_t)bh * dv + j) - mem) * bt;
		for (int i = 0; i < dk; i++) {
			float n = s[(size_t)i * dv] * decay + ks[i] * delta;
			so[(size_t)i * dv] = n;
			o += n * qs[i];
		}
	}
	if (gated) {
		float ss = block_sum(j < dv ? o * o : 0.0f, red);
		if (j < dv) {
			float zz = ld(z, (size_t)bh * dv + j);
			float r = o * rsqrtf(ss / (float)dv + eps) * w[j];
			st(y, (size_t)bh * dv + j, r * (zz / (1.0f + expf(-zz))));
		}
	} else if (j < dv) st(y, (size_t)bh * dv + j, o);
}

#define K(NAME, T, TZ) extern "C" __global__ void NAME(const T *q, const T *k, const T *v, const float *g, const float *beta, const float *S, float *So, const float *w, const TZ *z, T *y, \
	int Hk, int Hv, int dk, int dv, float scale, float eps, int l2, int gated) { gdr_step<T, TZ>(q, k, v, g, beta, S, So, w, z, y, Hk, Hv, dk, dv, scale, eps, l2, gated); }
K(gdr_step_f16_f16, __half, __half)
K(gdr_step_f16_f32, __half, float)
K(gdr_step_f32_f16, float, __half)
K(gdr_step_f32_f32, float, float)
