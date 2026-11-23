// SPDX-License-Identifier: MIT OR Apache-2.0
// The gated delta rule of several rows whose states live in a slot pool, updated where they sit (round 84 gathered the rows' states with get_rows and
// wrote them back with set_rows: about 3 ms of a 32-row decode step of Qwen3.5-0.8B on the 3090). ggml-cuda's own kernel (gated_delta_net.cu, the
// non-KDA form without snapshots), with the state of row `sequence` at pool + slots[sequence] * H * S_v * S_v, read and written in place: each warp
// reads its column of the state before the tokens and writes it after them, and no other warp touches that column. The same arithmetic in the same
// order as ggml's kernel.
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "unary.cuh"

static __device__ __forceinline__ float gdn_ld(const float *p) { return *p; }
static __device__ __forceinline__ float gdn_ld(const half *p) { return __half2float(*p); }
static __device__ __forceinline__ void gdn_st(float *p, float x) { *p = x; }
static __device__ __forceinline__ void gdn_st(half *p, float x) { *p = __float2half_rn(x); }

/* (round 93) ST: the pool's dtype; a Float16 state is read into Float32, advanced in Float32 and stored rounded to Float16 once a run */
template <int S_v, typename ST>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
skein_gdn_slots_kernel(const float *q, const float *k, const float *v, const float *g, const float *beta, ST *pool, const int32_t *slots,
                       float *dst, int64_t H, int64_t n_tokens, float scale, int64_t Hk)
{
	const uint32_t h_idx = blockIdx.x;
	const uint32_t sequence = blockIdx.y;
	const int lane = threadIdx.x;
	const int col = blockIdx.z * blockDim.y + threadIdx.y;
	constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
	static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
	constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
	ST *state = pool + (int64_t)slots[sequence] * H * S_v * S_v + (int64_t)h_idx * S_v * S_v + (int64_t)col * S_v;
	float *attn = dst + (sequence * n_tokens * H + h_idx) * S_v;
	float s_shard[rows_per_lane];
#pragma unroll
	for (int r = 0; r < rows_per_lane; r++) s_shard[r] = gdn_ld(&state[r * warp_size + lane]);
	for (int t = 0; t < n_tokens; t++) {
		const int64_t qo = ((int64_t)sequence * n_tokens * H + (int64_t)t * H + h_idx) * S_v;   /* (v: [S_v, H, T, B], contiguous) */
		/* (round 92) q, k: [S_v, Hk, T, B], value head h reads key head h / (H / Hk) (the heads were repeated into [S_v, H, T, B] before, two copies a layer) */
		const int64_t ko = ((int64_t)sequence * n_tokens * Hk + (int64_t)t * Hk + h_idx / (uint32_t)(H / Hk)) * S_v;
		const float *q_t = q + ko, *k_t = k + ko, *v_t = v + qo;
		const int64_t gb = (int64_t)sequence * n_tokens * H + (int64_t)t * H + h_idx;    /* (g, beta: [1, H, T, B]) */
		const float beta_val = beta[gb];
		float k_reg[rows_per_lane], q_reg[rows_per_lane];
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) {
			const int i = r * warp_size + lane;
			k_reg[r] = k_t[i];
			q_reg[r] = q_t[i];
		}
		const float g_val = expf(g[gb]);
		float kv_shard = 0.0f;
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) kv_shard += s_shard[r] * k_reg[r];
		const float kv_col = warp_reduce_sum<warp_size>(kv_shard);
		const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
		float attn_partial = 0.0f;
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) {
			s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
			attn_partial += s_shard[r] * q_reg[r];
		}
		const float attn_col = warp_reduce_sum<warp_size>(attn_partial);
		if (lane == 0) attn[col] = attn_col * scale;
		attn += S_v * H;
	}
#pragma unroll
	for (int r = 0; r < rows_per_lane; r++) gdn_st(&state[r * warp_size + lane], s_shard[r]);
}

extern "C" {

/* q, k [S_v, Hk, T, B] (Hk divides H), v [S_v, H, T, B]; dst [S_v, H, T, B] = the rule's output; the states of the B rows at pool[slots[b]] ([S_v, S_v, H] each, ggml's order) advanced in place; on be's
 * stream, not waited for. 0 on success */
int skein_gdn_slots(ggml_backend_t be, const float *q, const float *k, const float *v, const float *g, const float *beta, void *pool, bool f16,
                    const int32_t *slots, float *dst, int64_t S_v, int64_t H, int64_t T, int64_t B, int64_t Hk)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size, num_warps = 4;
	dim3 grid((unsigned)H, (unsigned)B, (unsigned)((S_v + num_warps - 1) / num_warps)), block((unsigned)(warp_size <= S_v ? warp_size : S_v), num_warps, 1);
	const float scale = 1.0f / sqrtf((float)S_v);
#define GDN_CASE(SV) case SV: if (f16) skein_gdn_slots_kernel<SV, half><<<grid, block, 0, st>>>(q, k, v, g, beta, (half *)pool, slots, dst, H, T, scale, Hk); \
	                       else skein_gdn_slots_kernel<SV, float><<<grid, block, 0, st>>>(q, k, v, g, beta, (float *)pool, slots, dst, H, T, scale, Hk); break;
	switch (S_v) {
	GDN_CASE(16) GDN_CASE(32) GDN_CASE(64) GDN_CASE(128)
	default: return 2;
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

}

// (round 92) One token's causal convolution of several rows whose windows live in a slot pool (ggml's ssm_conv over concat(state, x), the new state
// the window's last K - 1 values, written back with set_rows before): one thread per channel and row reads its K - 1 state values at
// pool + (slots[row] * C + c) * (K - 1) and its token's value, sums the taps in Float32 in ggml's order (ssm-conv.cu), and writes the window moved on
// by one where it sits. No other thread touches that channel of that slot. x and the pool in one dtype T (the state is exactly the inputs). silu:
// ggml's own (unary.cuh), as its ssm_conv applies it.
static __device__ __forceinline__ float conv_slots_f(float a) { return a; }
static __device__ __forceinline__ float conv_slots_f(half a) { return __half2float(a); }
template <typename T, int K, bool silu>
__global__ void skein_conv_slots_kernel(const T *x, T *pool, const int32_t *slots, const float *w, float *dst, int64_t C)
{
	const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
	if (c >= C) return;
	T *s = pool + ((int64_t)slots[row] * C + c) * (K - 1);
	const float *wc = w + c * K;
	T win[K];
#pragma unroll
	for (int j = 0; j < K - 1; j++) win[j] = s[j];
	win[K - 1] = x[row * C + c];
	float sumf = 0.0f;
#pragma unroll
	for (int j = 0; j < K; j++) sumf += conv_slots_f(win[j]) * wc[j];
	dst[row * C + c] = silu ? ggml_cuda_op_silu_single(sumf) : sumf;
#pragma unroll
	for (int j = 0; j < K - 1; j++) s[j] = win[j + 1];
}

/* dst [C, 1, B] (Float32), through silu or not; x [C, 1, B] and pool [K - 1, C, S] Float16 (f16) or Float32; w [K, C]; on be's stream, not waited for. 0 on success */
extern "C" int skein_conv_slots(ggml_backend_t be, const void *x, void *pool, const int32_t *slots, const float *w, float *dst, int f16, int silu, int64_t C, int64_t K, int64_t B)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const dim3 grid((unsigned)((C + 127) / 128), (unsigned)B);
#define SKEIN_CONV_SLOTS_T(T, k, sl) skein_conv_slots_kernel<T, k, sl><<<grid, 128, 0, st>>>((const T *)x, (T *)pool, slots, w, dst, C)
#define SKEIN_CONV_SLOTS(k) case k: \
		if (f16) { if (silu) SKEIN_CONV_SLOTS_T(half, k, true); else SKEIN_CONV_SLOTS_T(half, k, false); } \
		else { if (silu) SKEIN_CONV_SLOTS_T(float, k, true); else SKEIN_CONV_SLOTS_T(float, k, false); } break;
	switch (K) {
	SKEIN_CONV_SLOTS(3) SKEIN_CONV_SLOTS(4) SKEIN_CONV_SLOTS(5) SKEIN_CONV_SLOTS(9) SKEIN_CONV_SLOTS(15)
	default: return 2;
	}
#undef SKEIN_CONV_SLOTS
#undef SKEIN_CONV_SLOTS_T
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// argmax as skein-std writes it, over rows of n values (round 85: about 24 passes over a batched step's logits before): one block per row, one pass.
// out [3, rows] as three planes of rows: the first index of the largest (n where the row has a NaN), the first NaN's index (0: none), the first
// index that is not NaN (0: none). Float32, exact below 2^24
__global__ void skein_argmax_kernel(const float *x, float *out, int64_t n, int64_t rows)
{
	const int64_t row = blockIdx.x;
	const float *xr = x + row * n;
	float best = -INFINITY;
	int64_t bi = INT64_MAX, fnan = INT64_MAX, fnum = INT64_MAX;
	for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
		const float v = xr[j];
		if (v != v) { if (j < fnan) fnan = j; continue; }
		if (j < fnum) fnum = j;
		if (v > best || (v == best && j < bi)) { best = v; bi = j; }
	}
	__shared__ float sb[32];
	__shared__ int64_t si[32], sn[32], sf[32];
	const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
	for (int o = 16; o > 0; o >>= 1) {
		const float b2 = __shfl_xor_sync(0xffffffff, best, o);
		const int64_t i2 = __shfl_xor_sync(0xffffffff, bi, o), n2 = __shfl_xor_sync(0xffffffff, fnan, o), f2 = __shfl_xor_sync(0xffffffff, fnum, o);
		if (b2 > best || (b2 == best && i2 < bi)) { best = b2; bi = i2; }
		fnan = min(fnan, n2); fnum = min(fnum, f2);
	}
	if (lane == 0) { sb[w] = best; si[w] = bi; sn[w] = fnan; sf[w] = fnum; }
	__syncthreads();
	if (w == 0) {
		const int nw = blockDim.x / 32;
		best = lane < nw ? sb[lane] : -INFINITY; bi = lane < nw ? si[lane] : INT64_MAX; fnan = lane < nw ? sn[lane] : INT64_MAX; fnum = lane < nw ? sf[lane] : INT64_MAX;
		for (int o = 16; o > 0; o >>= 1) {
			const float b2 = __shfl_xor_sync(0xffffffff, best, o);
			const int64_t i2 = __shfl_xor_sync(0xffffffff, bi, o), n2 = __shfl_xor_sync(0xffffffff, fnan, o), f2 = __shfl_xor_sync(0xffffffff, fnum, o);
			if (b2 > best || (b2 == best && i2 < bi)) { best = b2; bi = i2; }
			fnan = min(fnan, n2); fnum = min(fnum, f2);
		}
		if (lane == 0) {
			out[row] = (float)(fnan != INT64_MAX ? n : bi);
			out[rows + row] = (float)(fnan != INT64_MAX ? fnan : 0);
			out[2 * rows + row] = (float)(fnum != INT64_MAX ? fnum : 0);
		}
	}
}

extern "C" int skein_argmax(ggml_backend_t be, const float *x, float *out, int64_t n, int64_t rows)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	skein_argmax_kernel<<<(unsigned)rows, 1024, 0, ctx->stream()>>>(x, out, n, rows);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
