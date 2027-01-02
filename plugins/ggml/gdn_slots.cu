// SPDX-License-Identifier: MIT OR Apache-2.0
// The gated delta rule of several rows whose states live in a slot pool, updated where they sit (round 84 gathered the rows' states with get_rows and
// wrote them back with set_rows: about 3 ms of a 32-row decode step of Qwen3.5-0.8B on the 3090). ggml-cuda's own kernel (gated_delta_net.cu, the
// non-KDA form without snapshots), with the state of row `sequence` at pool + slots[sequence] * H * S_v * S_v, read and written in place: each warp
// reads its column of the state before the tokens and writes it after them, and no other warp touches that column. The same arithmetic in the same
// order as ggml's kernel.
#include "common.cuh"
#include "pdl.cuh"
#include "ggml-backend-impl.h"
#include "unary.cuh"
#include "convert.cuh"   /* (ggml_cuda_cast: skein_rope) */

static __device__ __forceinline__ float gdn_ld(const float *p) { return *p; }
static __device__ __forceinline__ float gdn_ld(const half *p) { return __half2float(*p); }
static __device__ __forceinline__ void gdn_st(float *p, float x) { *p = x; }
static __device__ __forceinline__ void gdn_st(half *p, float x) { *p = __float2half_rn(x); }

/* (round 93) ST: the pool's dtype; a Float16 state is read into Float32, advanced in Float32 and stored rounded to Float16 once a run */
/* (ggml 1.0) ggml's kernel gives a warp four columns, each reduced over a quarter of the warp's lanes (gdn_cols_per_warp): CPW, the columns a warp,
 * as the ggml built against has it (1 before) */
#ifdef SKEIN_GGML_GDN_COLS
constexpr int skein_gdn_cpw = SKEIN_GGML_GDN_COLS;
#else
constexpr int skein_gdn_cpw = 1;
#endif
template <int S_v, typename ST>
__global__ void __launch_bounds__((ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v) * 4, 2)
skein_gdn_slots_kernel(const float *q, const float *k, const float *v, const float *g, const float *beta, ST *pool, const int32_t *slots,
                       float *dst, int64_t H, int64_t n_tokens, float scale, int64_t Hk, bool tiled, int64_t vt, int64_t vb, const int32_t *starts)
{
	ggml_cuda_pdl_sync();
	const uint32_t h_idx = blockIdx.x;
	const uint32_t sequence = blockIdx.y;
	/* (compiler 4, item 1+4) starts: a flat token batch, sequence b's tokens starts[b] .. starts[b + 1] - 1 of one row (its states at slots[b]) */
	const uint32_t row = starts ? 0 : sequence;
	const int64_t t0 = starts ? starts[sequence] : 0, nt = starts ? starts[sequence + 1] - t0 : n_tokens;
	constexpr int warp_size = ggml_cuda_get_physical_warp_size() < S_v ? ggml_cuda_get_physical_warp_size() : S_v;
	static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
	constexpr int lanes = warp_size / skein_gdn_cpw;   /* (the lanes of one column) */
	constexpr int rows_per_lane = S_v / lanes;
	const int lane = threadIdx.x % lanes;
	const int col = (blockIdx.z * blockDim.y + threadIdx.y) * skein_gdn_cpw + threadIdx.x / lanes;
	ST *state = pool + (int64_t)slots[sequence] * H * S_v * S_v + (int64_t)h_idx * S_v * S_v + (int64_t)col * S_v;
	float *attn = dst + (row * n_tokens * H + t0 * H + h_idx) * S_v;
	float s_shard[rows_per_lane];
#pragma unroll
	for (int r = 0; r < rows_per_lane; r++) s_shard[r] = gdn_ld(&state[r * lanes + lane]);
	for (int64_t t = t0; t < t0 + nt; t++) {
		const int64_t qo = (int64_t)row * vb + t * vt + (int64_t)h_idx * S_v;   /* (v: [S_v, H, T, B], its tokens vt and rows vb elements apart) */
		/* (round 92) q, k: [S_v, Hk, T, B], value head h reads key head h / (H / Hk) (the heads were repeated into [S_v, H, T, B] before, two copies a layer);
		 * (ternary round 3) tiled: key head h mod Hk */
		const int64_t ko = ((int64_t)row * n_tokens * Hk + t * Hk + (tiled ? h_idx % (uint32_t)Hk : h_idx / (uint32_t)(H / Hk))) * S_v;
		const float *q_t = q + ko, *k_t = k + ko, *v_t = v + qo;
		const int64_t gb = (int64_t)row * n_tokens * H + t * H + h_idx;    /* (g, beta: [1, H, T, B]) */
		const float beta_val = beta[gb];
		float k_reg[rows_per_lane], q_reg[rows_per_lane];
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) {
			const int i = r * lanes + lane;
			k_reg[r] = k_t[i];
			q_reg[r] = q_t[i];
		}
		const float g_val = expf(g[gb]);
		float kv_shard = 0.0f;
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) kv_shard += s_shard[r] * k_reg[r];
		const float kv_col = warp_reduce_sum<lanes>(kv_shard);
		const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;
		float attn_partial = 0.0f;
#pragma unroll
		for (int r = 0; r < rows_per_lane; r++) {
			s_shard[r] = g_val * s_shard[r] + k_reg[r] * delta_col;
			attn_partial += s_shard[r] * q_reg[r];
		}
		const float attn_col = warp_reduce_sum<lanes>(attn_partial);
		if (lane == 0) attn[col] = attn_col * scale;
		attn += S_v * H;
	}
#pragma unroll
	for (int r = 0; r < rows_per_lane; r++) gdn_st(&state[r * lanes + lane], s_shard[r]);
}

extern "C" {

/* (compiler 4, item 1+4) starts (or null): a flat token batch, B = 1 row of T tokens of which sequence b (of the grid's, here B the sequences) has
 * starts[b] .. starts[b + 1] - 1, its states at slots[b]; a sequence of no tokens leaves its state as it is.
 * q, k [S_v, Hk, T, B] (Hk divides H; value head h reads key head h / (H / Hk), or h mod Hk when tiled), v [S_v, H, T, B] (its heads contiguous, its
 * tokens vt and rows vb elements apart: ternary round 10, a view of the convolution's rows); dst [S_v, H, T, B] = the rule's output; the states of the B rows at pool[slots[b]] ([S_v, S_v, H] each, ggml's order) advanced in place; on be's
 * stream, not waited for. 0 on success */
int skein_gdn_slots(ggml_backend_t be, const float *q, const float *k, const float *v, const float *g, const float *beta, void *pool, bool f16,
                    const int32_t *slots, float *dst, int64_t S_v, int64_t H, int64_t T, int64_t B, int64_t Hk, bool tiled, int64_t vt, int64_t vb, const int32_t *starts)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const int warp_size = ggml_cuda_info().devices[ctx->device].warp_size, num_warps = 4;
	dim3 grid((unsigned)H, (unsigned)B, (unsigned)((S_v + skein_gdn_cpw * num_warps - 1) / (skein_gdn_cpw * num_warps))), block((unsigned)(warp_size <= S_v ? warp_size : S_v), num_warps, 1);
	const float scale = 1.0f / sqrtf((float)S_v);
#define GDN_CASE(SV) case SV: if (f16) skein_launch(skein_gdn_slots_kernel<SV, half>, grid, block, 0, st, q, k, v, g, beta, (half *)pool, slots, dst, H, T, scale, Hk, tiled, vt, vb, starts); \
	                       else skein_launch(skein_gdn_slots_kernel<SV, float>, grid, block, 0, st, q, k, v, g, beta, (float *)pool, slots, dst, H, T, scale, Hk, tiled, vt, vb, starts); break;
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
__global__ void skein_conv_slots_kernel(const T *x, T *pool, const int32_t *slots, const float *w, float *dst, int64_t C, int64_t xs, const int32_t *starts)
{
	ggml_cuda_pdl_sync();
	const int64_t c = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
	if (c >= C) return;
	T *s = pool + ((int64_t)slots[row] * C + c) * (K - 1);
	const float *wc = w + c * K;
	T win[K];
#pragma unroll
	for (int j = 0; j < K - 1; j++) win[j] = s[j];
	/* (compiler 4, item 1+4) starts: a flat token batch, row b's tokens starts[b] .. starts[b + 1] - 1, the window moved on by each in turn */
	const int64_t t0 = starts ? starts[row] : row, t1 = starts ? starts[row + 1] : row + 1;
	for (int64_t t = t0; t < t1; t++) {
		win[K - 1] = x[t * xs + c];
		float sumf = 0.0f;
#pragma unroll
		for (int j = 0; j < K; j++) sumf += conv_slots_f(win[j]) * wc[j];
		dst[t * C + c] = silu ? ggml_cuda_op_silu_single(sumf) : sumf;
#pragma unroll
		for (int j = 0; j < K - 1; j++) win[j] = win[j + 1];
	}
#pragma unroll
	for (int j = 0; j < K - 1; j++) s[j] = win[j];
}

/* (compiler 4, item 1+4) starts (or null): a flat token batch, B the sequences, x and dst one row of tokens, row b's starts[b] .. starts[b + 1] - 1.
 * dst [C, 1, B] (Float32), through silu or not; x [C, 1, B] (its rows xs elements apart: ternary round 10, a view of a joined product's rows) and
 * pool [K - 1, C, S] Float16 (f16) or Float32; w [K, C]; on be's stream, not waited for. 0 on success */
extern "C" int skein_conv_slots(ggml_backend_t be, const void *x, void *pool, const int32_t *slots, const float *w, float *dst, int f16, int silu, int64_t C, int64_t K, int64_t B, int64_t xs, const int32_t *starts)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const dim3 grid((unsigned)((C + 127) / 128), (unsigned)B);
#define SKEIN_CONV_SLOTS_T(T, k, sl) skein_launch(skein_conv_slots_kernel<T, k, sl>, grid, 128, 0, st, (const T *)x, (T *)pool, slots, w, dst, C, xs, starts)
#define SKEIN_CONV_SLOTS(k) case k: \
		if (f16) { if (silu) SKEIN_CONV_SLOTS_T(half, k, true); else SKEIN_CONV_SLOTS_T(half, k, false); } \
		else { if (silu) SKEIN_CONV_SLOTS_T(float, k, true); else SKEIN_CONV_SLOTS_T(float, k, false); } break;
	switch (K) {
	SKEIN_CONV_SLOTS(3) SKEIN_CONV_SLOTS(4) SKEIN_CONV_SLOTS(5) SKEIN_CONV_SLOTS(6) SKEIN_CONV_SLOTS(7) SKEIN_CONV_SLOTS(8) SKEIN_CONV_SLOTS(9) SKEIN_CONV_SLOTS(15)
	default: return 2;
	}
#undef SKEIN_CONV_SLOTS
#undef SKEIN_CONV_SLOTS_T
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// argmax as skein-std writes it, over rows of n values (round 85: about 24 passes over a batched step's logits before), one pass.
// out [3, rows] as three planes of rows: the first index of the largest (n where the row has a NaN), the first NaN's index (0: none), the first
// index that is not NaN (0: none). Float32, exact below 2^24 (the caller checks n rows < 2^24, so the indices are ints).
// (round 96) A row is split over P blocks when there are few rows (one block of 1024 threads took 99.5 us for a row of 248320 logits, the decode
// of one sequence; vLLM's 9 us): each block reduces its part, a second kernel combines the P parts of a row in order. Deterministic either way.
struct skein_am { float best; int bi, fnan, fnum; };
static __device__ __forceinline__ void skein_am_add(skein_am &a, const skein_am &b)
{
	if (b.best > a.best || (b.best == a.best && b.bi < a.bi)) { a.best = b.best; a.bi = b.bi; }
	a.fnan = min(a.fnan, b.fnan); a.fnum = min(a.fnum, b.fnum);
}
// the block's reduction of its threads' a (blockDim.x a multiple of 32, at most 1024); the result in thread 0
static __device__ __forceinline__ skein_am skein_am_block(skein_am a)
{
	__shared__ skein_am sh[32];
	const int lane = threadIdx.x % 32, w = threadIdx.x / 32;
	for (int o = 16; o > 0; o >>= 1) {
		skein_am b{ __shfl_xor_sync(0xffffffff, a.best, o), __shfl_xor_sync(0xffffffff, a.bi, o), __shfl_xor_sync(0xffffffff, a.fnan, o), __shfl_xor_sync(0xffffffff, a.fnum, o) };
		skein_am_add(a, b);
	}
	if (lane == 0) sh[w] = a;
	__syncthreads();
	if (w == 0) {
		a = lane < (int)blockDim.x / 32 ? sh[lane] : skein_am{ -INFINITY, INT_MAX, INT_MAX, INT_MAX };
		for (int o = 16; o > 0; o >>= 1) {
			skein_am b{ __shfl_xor_sync(0xffffffff, a.best, o), __shfl_xor_sync(0xffffffff, a.bi, o), __shfl_xor_sync(0xffffffff, a.fnan, o), __shfl_xor_sync(0xffffffff, a.fnum, o) };
			skein_am_add(a, b);
		}
	}
	return a;
}
static __device__ __forceinline__ void skein_am_write(const skein_am &a, float *out, int n, int rows, int row)
{
	out[row] = (float)(a.fnan != INT_MAX ? n : a.bi);
	out[rows + row] = (float)(a.fnan != INT_MAX ? a.fnan : 0);
	out[2 * rows + row] = (float)(a.fnum != INT_MAX ? a.fnum : 0);
}
// part blockIdx.x of row blockIdx.y: positions [p * per, (p + 1) * per) of the row; P = gridDim.x (1: the result itself, else into part[row][P])
__global__ void skein_argmax_kernel(const float *x, float *out, skein_am *part, int n, int rows, int per)
{
	ggml_cuda_pdl_sync();
	const int row = blockIdx.y, p = blockIdx.x, j1 = min(n, (p + 1) * per);
	const float *xr = x + (size_t)row * n;
	skein_am a{ -INFINITY, INT_MAX, INT_MAX, INT_MAX };
	for (int j = p * per + threadIdx.x; j < j1; j += blockDim.x) {
		const float v = xr[j];
		if (v != v) { if (j < a.fnan) a.fnan = j; continue; }
		if (j < a.fnum) a.fnum = j;
		if (v > a.best || a.bi == INT_MAX) { a.best = v; a.bi = j; }   // (a thread's positions rise: the first of equal values is kept; a row of -inf: its first)
	}
	a = skein_am_block(a);
	if (threadIdx.x == 0) {
		if (gridDim.x == 1) skein_am_write(a, out, n, rows, row);
		else part[(size_t)row * gridDim.x + p] = a;
	}
}
__global__ void skein_argmax_combine(const skein_am *part, float *out, int n, int rows, int P)
{
	ggml_cuda_pdl_sync();
	const int row = blockIdx.x;
	skein_am a{ -INFINITY, INT_MAX, INT_MAX, INT_MAX };
	for (int p = threadIdx.x; p < P; p += blockDim.x) skein_am_add(a, part[(size_t)row * P + p]);
	a = skein_am_block(a);
	if (threadIdx.x == 0) skein_am_write(a, out, n, rows, row);
}

extern "C" int skein_argmax(ggml_backend_t be, const float *x, float *out, int64_t n, int64_t rows)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	// parts of at least 4096 values a row, so that about two blocks per SM run (few rows); many rows: a block per row as before
	const int sms = ggml_cuda_info().devices[ctx->device].nsm;
	int P = (int)std::min<int64_t>(std::max<int64_t>(1, 2 * sms / std::max<int64_t>(rows, 1)), std::max<int64_t>(1, n / 4096));
	const int per = (int)((n + P - 1) / P);
	if (P == 1) {
		skein_launch(skein_argmax_kernel, dim3(1, (unsigned)rows), 1024, 0, ctx->stream(), x, out, nullptr, (int)n, (int)rows, per);
	} else {
		ggml_cuda_pool_alloc<skein_am> part(ctx->pool(), (size_t)(P * rows));
		skein_launch(skein_argmax_kernel, dim3((unsigned)P, (unsigned)rows), 256, 0, ctx->stream(), x, out, part.get(), (int)n, (int)rows, per);
		skein_launch(skein_argmax_combine, (unsigned)rows, 32 * std::min(32, (P + 31) / 32), 0, ctx->stream(), part.get(), out, (int)n, (int)rows, P);
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// (round 96) a residual add and the RMS norm of its sum in one kernel, the sum written too (the next layer's residual): ggml-cuda's rms_norm_f32 (norm.cu)
// with its weight, the same arithmetic in the same order (the sum as ggml's add makes it, its squares summed per thread over the same columns and
// reduced by ggml's block_reduce, the same block sizes): the same bits as the add and the norm apart, under every numerics
template <int block_size>
static __global__ void skein_add_rms_norm_kernel(const float *a, const float *b, const float *w, float *sum, float *dst, const int ncols, const float eps)
{
	ggml_cuda_pdl_sync();
	const int64_t row = blockIdx.x;
	const int tid = threadIdx.x;
	a += row * ncols; b += row * ncols; sum += row * ncols; dst += row * ncols;
	float tmp = 0.0f;
	for (int col = tid; col < ncols; col += block_size) {
		const float xi = a[col] + b[col];
		sum[col] = xi;
		tmp += xi * xi;
	}
	extern __shared__ float s_sum[];
	tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
	const float mean = tmp / ncols;
	const float scale = rsqrtf(mean + eps);
	for (int col = tid; col < ncols; col += block_size) {
		if (w) dst[col] = scale * sum[col] * w[col];
		else dst[col] = scale * sum[col];
	}
}

// the same with the row's sums kept in registers (at most per values a thread): the same values in the same order, no second read of the sum
template <int block_size, int per>
static __global__ void skein_add_rms_norm_reg(const float *a, const float *b, const float *w, float *sum, float *dst, const int ncols, const float eps)
{
	ggml_cuda_pdl_sync();
	const int64_t row = blockIdx.x;
	const int tid = threadIdx.x;
	a += row * ncols; b += row * ncols; sum += row * ncols; dst += row * ncols;
	float xs[per];
#pragma unroll
	for (int q = 0; q < per; q++) { const int col = tid + q * block_size; xs[q] = col < ncols ? a[col] + b[col] : 0.0f; }
	float tmp = 0.0f;
#pragma unroll
	for (int q = 0; q < per; q++) { const int col = tid + q * block_size; if (col < ncols) { sum[col] = xs[q]; tmp += xs[q] * xs[q]; } }
	extern __shared__ float s_sum[];
	tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
	const float mean = tmp / ncols;
	const float scale = rsqrtf(mean + eps);
#pragma unroll
	for (int q = 0; q < per; q++) {
		const int col = tid + q * block_size;
		if (col < ncols) dst[col] = w ? scale * xs[q] * w[col] : scale * xs[q];
	}
}

// (ggml 1.0) ggml-cuda's rms_norm of a row of a multiple of 4 values (its pointers 16-byte aligned) reads float4s: each thread sums the squares of
// vpt of them, each float4's four squares first (rms_norm_f32's do_vec form, its block sizes by the row's float4s). The same here
template <int block_size, int vpt>
static __global__ void skein_add_rms_norm_vec(const float *a, const float *b, const float *w, float *sum, float *dst, const int ncols, const float eps)
{
	ggml_cuda_pdl_sync();
	const int64_t row = blockIdx.x;
	const int tid = threadIdx.x, ncols4 = ncols / 4;
	const float4 *a4 = (const float4 *)(a + row * ncols), *b4 = (const float4 *)(b + row * ncols), *w4 = (const float4 *)w;
	float4 *s4 = (float4 *)(sum + row * ncols), *d4 = (float4 *)(dst + row * ncols);
	float4 xs[vpt];
	float tmp = 0.0f;
#pragma unroll
	for (int q = 0; q < vpt; q++) {
		const int i = tid + q * block_size;
		if (i < ncols4) {
			const float4 x = a4[i], y = b4[i];
			xs[q] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
			s4[i] = xs[q];
			tmp += xs[q].x*xs[q].x + xs[q].y*xs[q].y + xs[q].z*xs[q].z + xs[q].w*xs[q].w;
		}
	}
	extern __shared__ float s_sum[];
	tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
	const float scale = rsqrtf(tmp / ncols + eps);
#pragma unroll
	for (int q = 0; q < vpt; q++) {
		const int i = tid + q * block_size;
		if (i < ncols4) {
			float4 r = make_float4(scale*xs[q].x, scale*xs[q].y, scale*xs[q].z, scale*xs[q].w);
			if (w) { const float4 m = w4[i]; r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w; }
			d4[i] = r;
		}
	}
}

/* (round 96) dst[r][i] = x[r][idx[r][i]]: topk()'s values (ggml's get_rows over rows of one value: a block of 256 threads per value, 0.9 ms for a
 * row of 248320) */
static __global__ void skein_gather_rows_kernel(const float *x, const int32_t *idx, float *dst, const int64_t len, const int64_t k, const int64_t n)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const int64_t r = i / k;
	dst[i] = x[r * len + idx[i]];
}

extern "C" int skein_gather_rows(ggml_backend_t be, const float *x, const int32_t *idx, float *dst, int64_t len, int64_t k, int64_t rows)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	const int64_t n = k * rows;
	if (n > 0) skein_launch(skein_gather_rows_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), x, idx, dst, len, k, n);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (ternary round 2) dst = x quantised as ggml-cuda's copy to Q8_0 does it (cpy-utils.cuh: d = amax / 127 held as Float16, q = roundf(x * (1 / d)) of the
 * Float32 d) and dequantised as its get_rows does (q * d): a warp a block of 32 */
static __global__ void skein_q8_round_kernel(const float * x, float * dst, const int64_t n)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	const float v = i < n ? x[i] : 0.0f;
	float amax = fabsf(v);
	for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
	if (i >= n) return;
	const float d = amax / 127;
	const float id = d ? 1.0f / d : 0.0f;
	const int8_t q = (int8_t)roundf(v * id);
	dst[i] = (float)q * __half2float(__float2half(d));
}

extern "C" int skein_q8_round(ggml_backend_t be, const float *x, float *dst, int64_t n)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	if (n > 0) skein_launch(skein_q8_round_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), x, dst, n);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (round 96) dst[i] = c[i] != 0 ? a[i] : b[i], an operand of one value read for every i (where(): ggml has no select; the plugin's pairs and
 * get_rows read one value a row, 0.43 ms for 248320) */
static __global__ void skein_select_kernel(const float *c, const float *a, const float *b, float *dst, const int64_t n, const bool c1, const bool a1, const bool b1)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	dst[i] = c[c1 ? 0 : i] != 0.0f ? a[a1 ? 0 : i] : b[b1 ? 0 : i];
}

extern "C" int skein_select(ggml_backend_t be, const float *c, const float *a, const float *b, float *dst, int64_t n, int c1, int a1, int b1)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	if (n > 0) skein_launch(skein_select_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), c, a, b, dst, n, c1, a1, b1);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (widen round 14) dst[i] = x[i] - y[i] > 0 ? a[i] : b[i] (where(step(x - y), a, b) in one pass: the difference and its comparison as ggml's sub and
 * step compute them) */
static __global__ void skein_select_gt_kernel(const float *x, const float *y, const float *a, const float *b, float *dst, const int64_t n, const bool x1, const bool y1, const bool a1, const bool b1)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const float d = x[x1 ? 0 : i] - y[y1 ? 0 : i];
	dst[i] = d > 0.0f ? a[a1 ? 0 : i] : b[b1 ? 0 : i];
}

extern "C" int skein_select_gt(ggml_backend_t be, const float *x, const float *y, const float *a, const float *b, float *dst, int64_t n, int x1, int y1, int a1, int b1)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	if (n > 0) skein_launch(skein_select_gt_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), x, y, a, b, dst, n, x1, y1, a1, b1);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (widen round 5) dst = m (m nullptr: 0), then the rows of u added into rows idx[i] of dst (scatter_add along the outer axis: an embedding table's gradient), one
 * thread an element with atomicAdd (sums in no fixed order: deterministic plans keep ggml's GET_ROWS_BACK, whose kernel takes 93 ms for 4096 rows
 * of 576 into a 49152-row table, a thread per column over every index) */
static __global__ void skein_scatter_add_rows_kernel(const float *u, const int32_t *idx, float *dst, const int64_t R, const int64_t M, const int64_t n)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const int64_t j = idx[i / R];
	if (j < 0 || j >= M) return;   /* (out of range: the plan's index checks report it) */
	atomicAdd(&dst[j * R + i % R], u[i]);
}

extern "C" int skein_scatter_add_rows(ggml_backend_t be, const float *m, const float *u, const int32_t *idx, float *dst, int64_t R, int64_t M, int64_t N)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	if (!m && R * M > 0 && cudaMemsetAsync(dst, 0, (size_t)(R * M) * sizeof(float), ctx->stream()) != cudaSuccess) return 1;   /* (compiler 4: m none, into zeros) */
	if (m && dst != m && R * M > 0 && cudaMemcpyAsync(dst, m, (size_t)(R * M) * sizeof(float), cudaMemcpyDeviceToDevice, ctx->stream()) != cudaSuccess) return 1;
	const int64_t n = R * N;
	if (n > 0) skein_launch(skein_scatter_add_rows_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), u, idx, dst, R, M, n);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

extern "C" int skein_add_rms_norm(ggml_backend_t be, const float *a, const float *b, const float *w, float *sum, float *dst, int64_t ncols, int64_t rows, float eps)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	const size_t sh = 32 * sizeof(float);
	cudaStream_t st = ctx->stream();
#ifdef SKEIN_GGML_RMS_NORM_VEC
	const auto al = [](const void *p) { return p == nullptr || (uintptr_t)p % 16 == 0; };
	if (ncols % 4 == 0 && ncols <= 4 * 4096 && al(a) && al(b) && al(w) && al(sum) && al(dst)) {   /* (ggml's choice: rms_norm_f32_dispatch) */
		const int64_t n4 = ncols / 4;
		if (n4 <= 32) skein_launch(skein_add_rms_norm_vec<32, 1>, (unsigned)rows, 32, 0, st, a, b, w, sum, dst, (int)ncols, eps);
		else if (n4 <= 128) skein_launch(skein_add_rms_norm_vec<128, 1>, (unsigned)rows, 128, sh, st, a, b, w, sum, dst, (int)ncols, eps);
		else if (n4 <= 256) skein_launch(skein_add_rms_norm_vec<256, 1>, (unsigned)rows, 256, sh, st, a, b, w, sum, dst, (int)ncols, eps);
		else if (n4 <= 512) skein_launch(skein_add_rms_norm_vec<512, 1>, (unsigned)rows, 512, sh, st, a, b, w, sum, dst, (int)ncols, eps);
		else if (n4 <= 1024) skein_launch(skein_add_rms_norm_vec<1024, 1>, (unsigned)rows, 1024, sh, st, a, b, w, sum, dst, (int)ncols, eps);
		else skein_launch(skein_add_rms_norm_vec<1024, 4>, (unsigned)rows, 1024, sh, st, a, b, w, sum, dst, (int)ncols, eps);
		return cudaGetLastError() == cudaSuccess ? 0 : 1;
	}
#endif
	if (ncols < 1024) skein_launch(skein_add_rms_norm_reg<256, 4>, (unsigned)rows, 256, sh, st, a, b, w, sum, dst, (int)ncols, eps);   /* (ncols < 1024: at most 4 a thread) */
	else if (ncols <= 8 * 1024) skein_launch(skein_add_rms_norm_reg<1024, 8>, (unsigned)rows, 1024, sh, st, a, b, w, sum, dst, (int)ncols, eps);
	else skein_launch(skein_add_rms_norm_kernel<1024>, (unsigned)rows, 1024, sh, st, a, b, w, sum, dst, (int)ncols, eps);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (compiler 4) RoPE from one dtype to another (Float32 or BFloat16 in; Float32 out, a BFloat16 copy, or both: own_ropes()): ggml's API gives rope the dtype of its input,
 * so autocast's rope of a Float32 q (the norm's scale) read by BFloat16 attention was ggml's rope and a conversion of its own after it, and the
 * gradient a conversion before ggml's ROPE_BACK (Qwen3-0.6B: 112 launches a training step; torch.compile's Inductor writes the BFloat16 in the
 * kernel of the rope). The arithmetic of ggml-cuda's rope_norm and rope_neox (ggml/src/ggml-cuda/rope.cu of llama.cpp 29b52d398b29, MIT License,
 * Copyright (c) 2023-2026 The ggml authors), compiled with ggml's flags (-use_fast_math, as this file): the same values to the bit, rounded once
 * where they are stored. Only what the plugin's rope uses: no rotary offset, freq_scale 1 and no YaRN extrapolation (ext_factor 0: rope_yarn's
 * theta and mscale as they are), freq_factors or none, attn_factor; forward or backward (the sine negated, as ROPE_BACK) */
struct skein_rope_corr_dims { float v[2]; };
static __device__ float skein_rope_yarn_ramp(const float low, const float high, const int i0)
{
	const float y = (i0 / 2 - low) / max(0.001f, high - low);
	return 1.0f - min(1.0f, max(0.0f, y));
}
/* (ggml's rope_yarn as it is: its code, so that the compiler contracts it as ggml's; the plugin passes ext_factor 0) */
template <bool forward>
static __device__ void skein_rope_yarn(const float theta_extrap, const float freq_scale, const skein_rope_corr_dims corr_dims, const int64_t i0, const float ext_factor,
                                       float mscale, float &cos_theta, float &sin_theta)
{
	float theta_interp = freq_scale * theta_extrap;
	float theta = theta_interp;
	if (ext_factor != 0.0f) {
		float ramp_mix = skein_rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
		theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
		mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
	}
	cos_theta = cosf(theta) * mscale;
	sin_theta = sinf(theta) * mscale;
	if (!forward) sin_theta *= -1.0f;
}

/* (ggml's rope_norm and rope_neox, n_offs 0 and no set_rows; the store: Float32 into dst and its BFloat16 copy into dst16, either may be none) */
template <bool forward, bool has_ff, bool neox, typename T>
static __global__ void skein_rope_kernel(const T *x, float *dst, nv_bfloat16 *dst16, const int ne00, const int ne01, const int ne02, const int s01, const int s02, const int s03,
                                         const int s1, const int s2, const int s3, const int n_dims, const int32_t *pos, const float freq_scale, const float ext_factor,
                                         const float attn_factor, const skein_rope_corr_dims corr_dims, const float theta_scale, const float *freq_factors)
{
	const int i0 = 2 * (blockDim.y * blockIdx.y + threadIdx.y);
	if (i0 >= ne00) return;
	const int row_dst = blockDim.x * blockIdx.x + threadIdx.x;
	const uint32_t i3 = row_dst / (ne01 * ne02);
	const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
	const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;
	const int idst = (neox ? i0 / 2 : i0) + i1 * s1 + i2 * s2 + i3 * s3;
	const int ix = (neox ? i0 / 2 : i0) + i1 * s01 + i2 * s02 + i3 * s03;
	ggml_cuda_pdl_sync();
	const auto put = [&](int at, float v) { if (dst) dst[at] = v; if (dst16) dst16[at] = ggml_cuda_cast<nv_bfloat16>(v); };   /* (the copy rounded as vis_to_bf16) */
	if (i0 >= n_dims) {   /* (past the rotated part: as it is) */
		const int o = neox ? i0 / 2 : 0;
		put(idst + o + 0, ggml_cuda_cast<float>(x[ix + o + 0]));
		put(idst + o + 1, ggml_cuda_cast<float>(x[ix + o + 1]));
		return;
	}
	const int iw = i0;
	const float theta_base = pos[i2] * powf(theta_scale, iw / 2.0f);
	const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;
	float cos_theta;
	float sin_theta;
	skein_rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw, ext_factor, attn_factor, cos_theta, sin_theta);
	const int h = neox ? n_dims / 2 : 1;   /* (the pair: half the rotated part apart, or adjacent) */
	const float x0 = ggml_cuda_cast<float>(x[ix + 0]);
	const float x1 = ggml_cuda_cast<float>(x[ix + h]);
	/* (the contraction ggml's kernels compile to (their SASS, every variant): x0 cos - x1 sin with x1 sin rounded; the second, x0 sin + x1 cos
	 * with x1 cos rounded forward and x1 cos + x0 sin with x0 sin rounded backward (the sine negated there). Left to itself the compiler
	 * contracted these otherwise, a bit apart from ggml's rope in about one value in seven) */
	put(idst + 0, __fmaf_rn(x0, cos_theta, -__fmul_rn(x1, sin_theta)));
	put(idst + h, forward ? __fmaf_rn(x0, sin_theta, __fmul_rn(x1, cos_theta)) : __fmaf_rn(x1, cos_theta, __fmul_rn(x0, sin_theta)));
}

template <bool forward, bool neox, typename T>
static void skein_rope_launch(const void *x, float *dst, nv_bfloat16 *dst16, const int64_t ne[3], const int64_t sx[3], const int64_t sd[3], int n_dims, int64_t nr,
                              const int32_t *pos, float freq_base, float attn_factor, const float *ff, cudaStream_t st)
{
	const dim3 block(1, 256, 1);   /* (CUDA_ROPE_BLOCK_SIZE) */
	const dim3 grid((unsigned)nr, (unsigned)((ne[0] + 2 * 256 - 1) / (2 * 256)), 1);
	const float theta_scale = powf(freq_base, -2.0f / n_dims);
	if (ff) skein_launch(skein_rope_kernel<forward, true, neox, T>, grid, block, 0, st, (const T *)x, dst, dst16, (int)ne[0], (int)ne[1], (int)ne[2], (int)sx[0], (int)sx[1], (int)sx[2],
	                     (int)sd[0], (int)sd[1], (int)sd[2], n_dims, pos, 1.0f, 0.0f, attn_factor, skein_rope_corr_dims{ { 0.0f, 0.0f } }, theta_scale, ff);
	else skein_launch(skein_rope_kernel<forward, false, neox, T>, grid, block, 0, st, (const T *)x, dst, dst16, (int)ne[0], (int)ne[1], (int)ne[2], (int)sx[0], (int)sx[1], (int)sx[2],
	                  (int)sd[0], (int)sd[1], (int)sd[2], n_dims, pos, 1.0f, 0.0f, attn_factor, skein_rope_corr_dims{ { 0.0f, 0.0f } }, theta_scale, ff);
}

/* x [ne0 (the head dimension), ne1, ne2 (the positions' axis), rows...] with element strides sx (of dimensions 1, 2, 3), BFloat16 (x16) or Float32;
 * the result Float32 into dst and its BFloat16 copy into dst16 (each may be none), element strides sd; nr the rows (ne1 ne2 ne3) */
extern "C" int skein_rope(ggml_backend_t be, const void *x, int x16, float *dst, void *dst16, const int64_t ne[3], const int64_t sx[3], const int64_t sd[3], int n_dims,
                          int64_t nr, const int32_t *pos, float freq_base, float attn_factor, const float *ff, int neox, int forward)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	if (nr <= 0) return 0;
	if (ne[0] % 2) return 1;
	nv_bfloat16 *d16 = (nv_bfloat16 *)dst16;
#define SKEIN_ROPE_T(F, N) \
	if (x16) skein_rope_launch<F, N, nv_bfloat16>(x, dst, d16, ne, sx, sd, n_dims, nr, pos, freq_base, attn_factor, ff, st); \
	else skein_rope_launch<F, N, float>(x, dst, d16, ne, sx, sd, n_dims, nr, pos, freq_base, attn_factor, ff, st);
	if (forward && neox) { SKEIN_ROPE_T(true, true) }
	else if (forward) { SKEIN_ROPE_T(true, false) }
	else if (neox) { SKEIN_ROPE_T(false, true) }
	else { SKEIN_ROPE_T(false, false) }
#undef SKEIN_ROPE_T
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
