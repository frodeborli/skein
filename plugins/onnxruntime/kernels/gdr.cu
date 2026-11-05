// The gated delta rule, one decode step (the named composite gated_delta_rule_step of skein-std), as one CUDA kernel: compiled to a fatbin at
// build time, embedded in the onnxruntime plugin and launched on ONNX Runtime's stream by the custom op skein.GatedDeltaRuleStep (ops.c).
//
// Per batch b and value head h (one block), per value column j (one thread): with q, k of key head h / (Hv / Hk), l2-normalised (eps 1e-6 inside the
// root) and q scaled,
//   S = S * exp(g);  mem_j = sum_i S[i, j] k_i;  delta_j = (v_j - mem_j) * beta;  S[i, j] += k_i delta_j;  o_j = sum_i S[i, j] q_i
// all in Float32, the state [B, Hv, dk, dv] Float32; with gated: y_j = o_j * rsqrt(mean_j o^2 + eps) * w_j * silu(z_j), in the dtype of y; else y = o.
#include <cuda_fp16.h>
#include <stdint.h>

template <typename T> __device__ __forceinline__ float ld(const T *p, size_t i);
template <> __device__ __forceinline__ float ld<float>(const float *p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ float ld<__half>(const __half *p, size_t i) { return __half2float(p[i]); }
template <typename T> __device__ __forceinline__ void st(T *p, size_t i, float v);
template <typename T> __device__ __forceinline__ float rnd(float v);   /* v rounded to T */
template <> __device__ __forceinline__ float rnd<float>(float v) { return v; }
template <> __device__ __forceinline__ float rnd<__half>(float v) { return __half2float(__float2half_rn(v)); }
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
	int Hk, int Hv, int dk, int dv, float scale, float eps, int l2, int gated, const float *alog, const float *dtb, int raw, int gh)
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
		float decay, bt, mem = 0.0f;
		if (raw) {   /* g = -exp(A_log) * softplus(a + dt_bias) in Float32; beta = sigmoid(b) rounded to Float16 (the model computes it in its dtype) */
			float ga = gh ? __half2float(reinterpret_cast<const __half *>(g)[bh]) : g[bh], gb = gh ? __half2float(reinterpret_cast<const __half *>(beta)[bh]) : beta[bh];
			float x = ga + dtb[h], sp = fmaxf(x, 0.0f) + logf(1.0f + expf(-fabsf(x)));
			decay = expf(-expf(alog[h]) * sp);
			bt = __half2float(__float2half_rn(1.0f / (1.0f + expf(-gb))));
		} else { decay = expf(g[bh]); bt = beta[bh]; }
		const float *s = S + (size_t)bh * dk * dv + j;
		float *so = So + (size_t)bh * dk * dv + j;
		/* the products and sums as explicit Float32 operations (the contraction nvcc chose for the loop as first written; the tokens depend on it) */
		if (dk == 128) {   /* the column in registers: all of it loaded at once (the loads in flight), read once instead of twice */
			float c[128];
#pragma unroll
			for (int i = 0; i < 128; i++) c[i] = s[(size_t)i * dv];
#pragma unroll
			for (int i = 0; i < 128; i++) mem = __fmaf_rn(__fmul_rn(c[i], decay), ks[i], mem);
			float delta = __fmul_rn(ld(v, (size_t)bh * dv + j) - mem, bt);
#pragma unroll
			for (int i = 0; i < 128; i++) {
				float n = __fmaf_rn(c[i], decay, __fmul_rn(ks[i], delta));
				so[(size_t)i * dv] = n;
				o = __fmaf_rn(n, qs[i], o);
			}
		} else {
			for (int i = 0; i < dk; i++) mem = __fmaf_rn(__fmul_rn(s[(size_t)i * dv], decay), ks[i], mem);
			float delta = __fmul_rn(ld(v, (size_t)bh * dv + j) - mem, bt);
			for (int i = 0; i < dk; i++) {
				float n = __fmaf_rn(s[(size_t)i * dv], decay, __fmul_rn(ks[i], delta));
				so[(size_t)i * dv] = n;
				o = __fmaf_rn(n, qs[i], o);
			}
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
	int Hk, int Hv, int dk, int dv, float scale, float eps, int l2, int gated, const float *alog, const float *dtb, int raw, int gh) { gdr_step<T, TZ>(q, k, v, g, beta, S, So, w, z, y, Hk, Hv, dk, dv, scale, eps, l2, gated, alog, dtb, raw, gh); }
K(gdr_step_f16_f16, __half, __half)
K(gdr_step_f16_f32, __half, float)
K(gdr_step_f32_f16, float, __half)
K(gdr_step_f32_f32, float, float)

// silu(x) = x * sigmoid(x) as ONNX Runtime's CUDA kernel computes it in T (the decomposition x * sigmoid(x) becomes its QuickGelu): exp, the sum,
// the quotient, (1 -) and the product each rounded to T; in Float32 a single rounding
template <typename T> __device__ __forceinline__ float silu_as_ort(float x)
{
	float sg;
	if (x >= 0.0f) { float e = rnd<T>(expf(-x)); sg = rnd<T>(1.0f / rnd<T>(1.0f + e)); }
	else { float e = rnd<T>(expf(x)); sg = rnd<T>(1.0f - rnd<T>(1.0f / rnd<T>(1.0f + e))); }
	return rnd<T>(x * sg);
}

// causal_conv1d_update with SiLU (the decode step of a short causal convolution, Mamba / gated DeltaNet): per channel c of x [B, C], the window
// [state[c, 0..K-2], x[c]] times the taps w [C, K], summed, then silu; the new state is the window without its first element. The arithmetic of the
// decomposition in the dtype T: each product and each partial sum rounded to T, silu(x) = x * sigmoid(x) computed in Float32 and rounded once.
template <typename T>
__device__ void conv_update(const T *x, const T *state, const T *w, T *y, T *so, int B, int C, int K, int act)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= B * C) return;
	int b = i / C, c = i % C;
	const T *sp = state + ((size_t)b * C + c) * (K - 1);
	T *sn = so + ((size_t)b * C + c) * (K - 1);
	float acc = 0.0f;
	for (int j = 0; j < K; j++) {
		float in = j < K - 1 ? ld(sp, (size_t)j) : ld(x, (size_t)i);
		float p = rnd<T>(ld(w, (size_t)c * K + j) * in);
		acc = j == 0 ? p : rnd<T>(acc + p);
		if (j > 0) st(sn, (size_t)(j - 1), in);
	}
	if (act) acc = silu_as_ort<T>(acc);
	st(y, (size_t)i, acc);
}
#define KC(NAME, T) extern "C" __global__ void NAME(const T *x, const T *state, const T *w, T *y, T *so, int B, int C, int K, int act) { conv_update<T>(x, state, w, y, so, B, C, K, act); }
KC(conv_update_f16, __half)
KC(conv_update_f32, float)

// RMSNorm over the last axis (the composites rms_norm and add_rms_norm): one block per row; with r, the row is x + r rounded to T (the residual add
// of the decomposition, also written to sum); the statistics in Float32, y = gamma * v * rsqrt(mean(v^2) + eps) with gamma = w (or 1 + w) in Float32,
// rounded once to T (the order of ONNX Runtime's SimplifiedLayerNormalization, which the decomposition ran as).
template <typename T>
__device__ void rms_rows(const T *x, const T *r, const float *w, T *y, T *sum, int rows, int D, float eps, int offset)
{
	extern __shared__ float rsh[];
	int row = blockIdx.x;
	if (row >= rows) return;
	size_t base = (size_t)row * D;
	float ss = 0.0f;
	for (int i = threadIdx.x; i < D; i += blockDim.x) {
		float v = ld(x, base + i);
		if (r) { v = rnd<T>(v + ld(r, base + i)); st(sum, base + i, v); }
		ss += v * v;
	}
	ss = block_sum(ss, rsh);
	float inv = rsqrtf(ss / (float)D + eps);
	for (int i = threadIdx.x; i < D; i += blockDim.x) {
		float v = r ? ld(sum, base + i) : ld(x, base + i);
		float g = offset ? 1.0f + w[i] : w[i];
		st(y, base + i, g * v * inv);
	}
}
#define KR(NAME, T) extern "C" __global__ void NAME(const T *x, const T *r, const float *w, T *y, T *sum, int rows, int D, float eps, int offset) { rms_rows<T>(x, r, w, y, sum, rows, D, eps, offset); }
KR(rms_rows_f16, __half)
KR(rms_rows_f32, float)

// The gate and up projections of a SwiGLU MLP with 4-bit weights, one token (the composite matmul_nbits_swiglu of skein-std at M = 1):
// out[n] = silu(x . Wg[n]) * (x . Wu[n]), in Float16. Each product is ONNX Runtime's MatMulNBits for M = 1 bit for bit (its kernel
// MatMulFloat4BitsKernelM1, contrib_ops/cuda/quantization/matmul_4bits_m1_impl.cuh of 1.31, MIT: the same split of K over the lanes of a warp,
// the same Float16 arithmetic per lane, the same reduction), rounded to Float16; silu and the product round as the unfused graph does
// (QuickGelu, then Mul). One warp computes the gate row and the up row of one output, so the activation is read and permuted once for both;
// one launch instead of four.
__device__ __forceinline__ void i4_to_h2x4(uint32_t value, half2 *out)
{
	uint32_t *h = reinterpret_cast<uint32_t *>(out);
	constexpr uint32_t lut = (0xf0 & 0xcc) | 0xaa, bottom = 0x000f000f, top = 0x00f000f0, magic = 0x64006400;
	const uint32_t top_i4s = value >> 8;
	asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[0]) : "r"(value), "n"(bottom), "n"(magic), "n"(lut));
	asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[1]) : "r"(value), "n"(top), "n"(magic), "n"(lut));
	asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[2]) : "r"(top_i4s), "n"(bottom), "n"(magic), "n"(lut));
	asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[3]) : "r"(top_i4s), "n"(top), "n"(magic), "n"(lut));
	constexpr uint32_t sixteenth = 0x2c002c00, neg64 = 0xd400d400;
	asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[0]) : "r"(h[0]), "r"(magic));
	asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[1]) : "r"(h[1]), "r"(sixteenth), "r"(neg64));
	asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[2]) : "r"(h[2]), "r"(magic));
	asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[3]) : "r"(h[3]), "r"(sixteenth), "r"(neg64));
}
// the eight activations of a lane in the order of the nibbles above: (0, 4), (1, 5), (2, 6), (3, 7)
__device__ __forceinline__ uint4 permute_a(uint4 a)
{
	uint4 p;
	asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p.x) : "r"(a.x), "r"(a.z), "r"(0x5410));
	asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p.y) : "r"(a.x), "r"(a.z), "r"(0x7632));
	asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p.z) : "r"(a.y), "r"(a.w), "r"(0x5410));
	asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(p.w) : "r"(a.y), "r"(a.w), "r"(0x7632));
	return p;
}
__device__ __forceinline__ void acc8(uint32_t w, half scale, uint8_t zp, uint4 a, half *sums)
{
	half2 s2 = {scale, scale};
	half za = -scale * __short2half_rn(zp);
	half2 z2 = {za, za};
	half2 e[4];
	i4_to_h2x4(w, e);
	half2 v0 = e[0] * s2 + z2, v1 = e[1] * s2 + z2, v2 = e[2] * s2 + z2, v3 = e[3] * s2 + z2;
	half2 *s = reinterpret_cast<half2 *>(sums);
	s[0] = s[0] + v0 * *reinterpret_cast<half2 *>(&a.x);
	s[1] = s[1] + v1 * *reinterpret_cast<half2 *>(&a.y);
	s[2] = s[2] + v2 * *reinterpret_cast<half2 *>(&a.z);
	s[3] = s[3] + v3 * *reinterpret_cast<half2 *>(&a.w);
}
// Two rows of 4-bit weights times the activation a (K features), each as one warp of MatMulFloat4BitsKernelM1 computes it; the warp holds both, so a is read
// and permuted once. b0, b1: the rows' bytes; sg0, sg1 and zg0, zg1: their scales and packed zero points (global memory; NULL: 8), staged in the warp's part
// of the shared memory sh (scales, then zero points one to a byte). Returns the two sums in Float32 (lane 0; before the rounding to Float16).
template <int BS, bool ZP>
__device__ __forceinline__ float2 two_rows(const half *a, const uint8_t *b0, const uint8_t *b1, const half *sg0, const half *sg1, const uint8_t *zg0, const uint8_t *zg1, int k, char *sh)
{
	constexpr int KI = 256;
	const int lane = threadIdx.x, nb = (k + BS - 1) / BS, zk = (nb + 1) / 2;
	half *sc0 = reinterpret_cast<half *>(sh), *sc1 = sc0 + nb;
	uint8_t *zp0 = reinterpret_cast<uint8_t *>(sc1 + nb), *zp1 = zp0 + 2 * zk;
	for (int i = lane; i < nb; i += 32) { sc0[i] = sg0[i]; sc1[i] = sg1[i]; }
	if (ZP) {
		for (int i = lane; i < zk; i += 32) {
			uint8_t z = zg0[i]; zp0[2 * i] = z & 15; zp0[2 * i + 1] = z >> 4;
			z = zg1[i]; zp1[2 * i] = z & 15; zp1[2 * i + 1] = z >> 4;
		}
	}
	__syncwarp();
	a += lane << 3;
	b0 += lane * 4; b1 += lane * 4;
	half s0[8], s1[8];
	for (int j = 0; j < 8; j++) { s0[j] = __float2half(0.f); s1[j] = __float2half(0.f); }
	int kid = 0, t = lane * 8 / BS;
#define TR_STEP(U)                                                                                             \
	for (const int bound = k - k % (U * KI); kid < bound; kid += U * KI) {                                       \
		_Pragma("unroll") for (int i = 0; i < U; i++) {                                                          \
			uint32_t w0 = *reinterpret_cast<const uint32_t *>(b0 + KI / 2 * i);                                  \
			uint32_t w1 = *reinterpret_cast<const uint32_t *>(b1 + KI / 2 * i);                                  \
			uint4 va = permute_a(*reinterpret_cast<const uint4 *>(a + kid + i * KI));                            \
			int tt = t + KI / BS * i;                                                                            \
			acc8(w0, sc0[tt], ZP ? zp0[tt] : (uint8_t)8, va, s0);                                                \
			acc8(w1, sc1[tt], ZP ? zp1[tt] : (uint8_t)8, va, s1);                                                \
		}                                                                                                        \
		b0 += KI / 2 * U; b1 += KI / 2 * U; t += KI / BS * U;                                                    \
	}
	TR_STEP(8)
	TR_STEP(4)
	TR_STEP(1)
#undef TR_STEP
	if (kid + lane * 8 < k) {
		uint4 va = permute_a(*reinterpret_cast<const uint4 *>(a + kid));
		acc8(*reinterpret_cast<const uint32_t *>(b0), sc0[t], ZP ? zp0[t] : (uint8_t)8, va, s0);
		acc8(*reinterpret_cast<const uint32_t *>(b1), sc1[t], ZP ? zp1[t] : (uint8_t)8, va, s1);
	}
	float g = (float)(s0[0] + s0[1] + s0[2] + s0[3] + s0[4] + s0[5] + s0[6] + s0[7]);
	float u = (float)(s1[0] + s1[1] + s1[2] + s1[3] + s1[4] + s1[5] + s1[6] + s1[7]);
	for (int i = 16; i > 0; i >>= 1) { g += __shfl_down_sync(0xffffffffu, g, i); u += __shfl_down_sync(0xffffffffu, u, i); }
	return make_float2(g, u);
}
// the shared memory of a block of 4 warps for two_rows()
__host__ __device__ constexpr int two_rows_smem(int nb) { return 4 * (2 * nb * 2 + 4 * ((nb + 1) / 2)); }

// matmul_nbits_swiglu: one warp per output n (the gate row n and the up row n), 4 to a block
template <int BS, bool ZP>
__device__ void swiglu_nbits(half *out, const half *a, const uint8_t *bg, const half *sg, const uint8_t *zg, const uint8_t *bu, const half *su, const uint8_t *zu, int n, int k)
{
	extern __shared__ char sw_sh[];
	const int row = blockIdx.x * 4 + threadIdx.y, nb = (k + BS - 1) / BS, zk = (nb + 1) / 2;
	if (row >= n) return;
	const size_t rb = (size_t)row * nb * (BS / 2);
	float2 r = two_rows<BS, ZP>(a, bg + rb, bu + rb, sg + (size_t)row * nb, su + (size_t)row * nb, ZP ? zg + (size_t)row * zk : NULL, ZP ? zu + (size_t)row * zk : NULL, k,
		sw_sh + threadIdx.y * (two_rows_smem(nb) / 4));
	if (threadIdx.x == 0) out[row] = __float2half_rn(silu_as_ort<__half>(rnd<__half>(r.x)) * rnd<__half>(r.y));
}
#define KS(BS, ZP) extern "C" __global__ void __launch_bounds__(128) swiglu_nbits_b##BS##_z##ZP(half *out, const half *a, const uint8_t *bg, const half *sg, const uint8_t *zg, const uint8_t *bu, const half *su, const uint8_t *zu, int n, int k) \
	{ swiglu_nbits<BS, ZP>(out, a, bg, sg, zg, bu, su, zu, n, k); }
KS(32, 0) KS(32, 1) KS(64, 0) KS(64, 1) KS(128, 0) KS(128, 1)

// matmul_nbits for one row of Float16, up to four weights that share the activation (the rows of all of them in one launch): one warp per two rows of a
// weight, 4 warps to a block; y[p] = a Wp^T rounded to Float16 as MatMulNBits does. off: the first row of each weight in the joined row space (off[np] = all).
struct mnb_args { const half *a; const uint8_t *b[4]; const half *s[4]; const uint8_t *z[4]; half *y[4]; int off[5]; int np, k; };
template <int BS, bool ZP>
__device__ void mnb_rows(const mnb_args &A)
{
	extern __shared__ char mn_sh[];
	const int row0 = (blockIdx.x * 4 + threadIdx.y) * 2, nb = (A.k + BS - 1) / BS, zk = (nb + 1) / 2;
	if (row0 >= A.off[A.np]) return;
	int p = 0;
	while (p + 1 < A.np && row0 >= A.off[p + 1]) p++;
	const int r = row0 - A.off[p];
	const size_t rb = (size_t)r * nb * (BS / 2);
	float2 v = two_rows<BS, ZP>(A.a, A.b[p] + rb, A.b[p] + rb + nb * (BS / 2), A.s[p] + (size_t)r * nb, A.s[p] + (size_t)(r + 1) * nb,
		ZP ? A.z[p] + (size_t)r * zk : NULL, ZP ? A.z[p] + (size_t)(r + 1) * zk : NULL, A.k, mn_sh + threadIdx.y * (two_rows_smem(nb) / 4));
	if (threadIdx.x == 0) { A.y[p][r] = __float2half_rn(v.x); A.y[p][r + 1] = __float2half_rn(v.y); }
}
#define KM(BS, ZP) extern "C" __global__ void __launch_bounds__(128) mnb_m1_b##BS##_z##ZP(mnb_args a) { mnb_rows<BS, ZP>(a); }
KM(32, 0) KM(32, 1) KM(64, 0) KM(64, 1) KM(128, 0) KM(128, 1)
