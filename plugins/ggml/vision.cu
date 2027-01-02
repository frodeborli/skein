// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's own operations of convolutional models on ggml-cuda's stream (vision.h): conv2d, group_norm (with silu), nearest upsampling.
//
// conv2d. y[n, o, p] = sum_k col[n, k, p] w[o, k] over k = (c, i, j) and the output positions p: one matrix product per band of output rows. The
// columns of a band are staged in the weight's 16-bit dtype (Float16 or BFloat16: the activation rounded to it, as the matmul precision that
// chose this kernel allows), channel planes one after another, so that the staged band is the column-major matrix [positions, C KH KW], the
// weight's bytes as they are the column-major [C KH KW, O], and the product lands in y's planes where they are (leading dimension Ho Wo):
// no transposes and no copies. The products are summed in Float32 on the tensor cores (cuBLAS). A band is as many output rows as fit the
// staging bound (STAGE_BYTES), at least one: the staging does not grow with the image (a 1024 x 1024 convolution of 128 channels would stage
// 2.4 GB at once). A 1 x 1 convolution stages the rounded activation alone.
//
// group_norm. A sample's group is a contiguous run of C / G channel planes: its mean (pass 1), its centred sum of squares (pass 2: the
// variance of the decomposition, no cancellation of a large mean), then (x - mean) rsqrt(var + eps) w[c] + b[c], through silu where the graph
// has it (pass 3). The sums: Float32 within a thread's 64 values, double across threads and blocks, the blocks' partial sums added in their
// order (the same sums on every run).
#include "dev_oom.h"
#include "vision.h"
#include "scale16.cuh"
#include "common.cuh"
#include "ggml-backend-impl.h"
#include <cublasLt.h>
#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr size_t STAGE_BYTES = (size_t)128 << 20;   /* the staged columns of one band, at most (one output row where a row alone is more) */
constexpr int LNG_ROWS = 64;   /* (widen round 13) layer_norm_grad: the rows of a band of the column sums (compiler 4: Float32 throughout, as torch's) */
constexpr int GN_PER_THREAD = 64, GN_THREADS = 256, GN_CHUNK = GN_PER_THREAD * GN_THREADS;

/* (widen round 12) the scratch memory an operation asks for, in parts (staged columns, a product's result, partial sums): the kernels take their
 * sizes from here, and the parts lie in one buffer of the device (scratch_parts()), so a plan holds the largest of its operations' totals outside
 * the graph's memory (skein_vision_scratch_need()). Round 11's kernels had a buffer per purpose, each grown to the largest of its own: ResNet-50's
 * step held a convolution's staged columns and conv2d_grad's two at once, though no two of its operations run at once */
constexpr int SCRATCH_SLOTS = VIS_SCRATCH_SLOTS;
constexpr size_t MATMUL_LT_WS = (size_t)4 << 20;   /* (compiler 4) cuBLASLt's workspace for a product with its add (matmul_lt()) */
constexpr int AG_SPLIT = 64;   /* (the blocks of pass 0 per sample and key head: their largest |dy| each, which every block of the passes after reduces) */
/* (widen round 14) attention_grad's pass 2: a block per 64 keys of a key head looped over its G query heads, one after another: SmolLM2's 9 query
 * heads on 3 key heads at 4 x 1024 tokens gave 192 blocks of 3 query heads each, 2 a multiprocessor, the longest (the first keys, seen by every
 * query) 3 times as long as the GPU's other work. Grouped heads now go a block per query head, the G partials summed after (scratch) */
int ag_splits(const VisOp &o) { return o.Hk > 0 && o.Hq / o.Hk > 1 ? (int)(o.Hq / o.Hk) : 1; }
/* (compiler 4) the parts of a column sum's rows (vis_colsum) */
/* (about 512 groups: of 128 columns, vis_colsum_v's Float32 width) */
static int64_t colsum_parts(int64_t n, int64_t c) { const int64_t cb = (c + 127) / 128; return std::max<int64_t>(1, std::min<int64_t>((512 + cb - 1) / cb, n / 64)); }
void scratch_need(const VisOp &o, size_t need[SCRATCH_SLOTS])
{
	for (int k = 0; k < SCRATCH_SLOTS; k++) need[k] = 0;
	switch (o.kind) {
	case VIS_CONV2D: {
		if (o.packed) break;   /* (the implicit kernel: no columns) */
		const bool f32 = o.wtype == VIS_W_F32;
		const int64_t K = o.C * o.KH * o.KW, M = o.Ho * o.Wo, es = f32 ? 4 : 2;
		if (f32 && o.KH == 1 && o.KW == 1 && o.sh == 1 && o.sw == 1 && o.ph == 0 && o.pw == 0) break;   /* (a sample is its own columns) */
		if (K * M <= (int64_t)(STAGE_BYTES / es)) { need[0] = (size_t)(std::min<int64_t>(o.N, (int64_t)(STAGE_BYTES / es) / (K * M)) * K * M) * es; break; }   /* (whole samples) */
		const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(o.Ho, (int64_t)(STAGE_BYTES / es) / std::max<int64_t>(1, K * o.Wo)));
		need[0] = (size_t)(K * rows * o.Wo) * es;
		break;
	}
	case VIS_LINEAR: {
		const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(o.N, (int64_t)(STAGE_BYTES / 2) / std::max<int64_t>(1, std::max(o.C, o.O))));
		need[0] = (size_t)(o.C * rows) * 2;
		if (o.sums16) need[3] = (size_t)(o.O * rows) * 2;
		need[4] = (size_t)rows * 4;   /* (the rows' scales: stage_f16) */
		break;
	}
	case VIS_GEGLU: {
		const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(o.N, (int64_t)(STAGE_BYTES / 4) / std::max<int64_t>(1, std::max(o.C, o.O))));
		need[0] = (size_t)(o.C * rows) * 2;
		need[3] = (size_t)(o.O * rows) * 4;
		need[4] = (size_t)rows * 4;   /* (the rows' scales: stage_f16) */
		break;
	}
	case VIS_MATMUL:
		if (o.mm_bias || o.mm_acc) need[0] = MATMUL_LT_WS;   /* (cuBLASLt's workspace: matmul_lt()) */
		break;
	case VIS_GROUP_NORM: {
		const int64_t nspans = o.N * o.G, L = (o.C / o.G) * o.S;
		need[1] = (size_t)(nspans * ((L + GN_CHUNK - 1) / GN_CHUNK)) * 8;
		need[2] = (size_t)nspans * 16;
		break;
	}
	case VIS_CONV2D_GRAD: {
		const int64_t K = o.C * o.KH * o.KW, M = o.Ho * o.Wo;
		const int64_t G = std::max<int64_t>(1, std::min<int64_t>(o.N, (int64_t)(2 * STAGE_BYTES / 4) / std::max<int64_t>(1, (K + o.O) * M)));
		need[4] = (size_t)(K * G * M) * 4;
		need[5] = (size_t)(o.O * G * M) * 4;
		break;
	}
	case VIS_COLSUM: {
		const int64_t P = colsum_parts(o.N, o.C);
		if (P > 1) need[0] = (size_t)(P * o.C) * 4;   /* (the parts' sums) */
		break;
	}
	case VIS_ATTENTION:
		if (o.v_scale) need[1] = (size_t)(o.B * o.Hk * AG_SPLIT) * 4;   /* (v's pieces, vis_absmax) */
		break;
	case VIS_ATTENTION_GRAD: {
		const int gs = ag_splits(o);
		if (gs > 1) need[0] = (size_t)(2 * gs * o.B * o.Hk * o.Sk * o.D) * 4;
		break;
	}
	case VIS_LAYER_NORM_GRAD: case VIS_RMS_DW: {   /* (widen round 13) each row's mean and rstd; the column sums' partials per band of LNG_ROWS rows */
		need[1] = (size_t)(2 * o.D * ((o.N + LNG_ROWS - 1) / LNG_ROWS)) * sizeof(float);
		need[2] = (size_t)(2 * o.N) * sizeof(float);
		break;
	}
	case VIS_BATCH_NORM: case VIS_BATCH_NORM_GRAD: {
		const int64_t M = o.N * o.S, P = std::max<int64_t>(1, std::min<int64_t>((M + 4095) / 4096, (2048 + o.C - 1) / o.C));
		need[6] = (size_t)(2 * o.C * P) * sizeof(double);
		break;
	}
	}
}

std::mutex mu;
std::map<std::pair<int, int>, std::pair<void *, size_t>> bufs;   /* (device, purpose) -> the buffer and its size */
std::vector<std::pair<int, void *>> retired;                     /* (device, a buffer that was outgrown) */
std::map<int, cublasHandle_t> handles;

/* a buffer per device and purpose, grown as needed and kept until the plugin shuts down (skein_vision_shutdown()): a CUDA graph of a whole
 * run (run_graph.cu) may have it in its kernels' arguments, so a buffer that is outgrown is kept too (each growth at least half as much
 * again: all of them together under three times the largest) */
void *scratch(int device, int slot, size_t bytes)
{
	std::lock_guard<std::mutex> lk(mu);
	auto &e = bufs[{ device, slot }];
	if (e.second < bytes) {
		if (e.first) retired.push_back({ device, e.first });
		const size_t grown = std::max(bytes, e.second + e.second / 2);
		e = { nullptr, 0 };
		if (skein_dev_malloc((void **)&e.first, grown) != 0) { return nullptr; }
		e.second = grown;
	}
	return e.first;
}

/* the parts of one operation's scratch (need, from scratch_need()) in the device's buffer, each at a 256-byte boundary: at[k] (nullptr where a part is
 * empty). false: no memory */
size_t scratch_total(const size_t need[SCRATCH_SLOTS])
{
	size_t t = 0;
	for (int k = 0; k < SCRATCH_SLOTS; k++) if (need[k]) t += (need[k] + 255) / 256 * 256;
	return t;
}
bool scratch_parts(int device, const size_t need[SCRATCH_SLOTS], void *at[SCRATCH_SLOTS])
{
	const size_t total = scratch_total(need);
	char *b = total ? (char *)scratch(device, 0, total) : nullptr;
	if (total && !b) return false;
	size_t off = 0;
	for (int k = 0; k < SCRATCH_SLOTS; k++) { at[k] = need[k] ? b + off : nullptr; if (need[k]) off += (need[k] + 255) / 256 * 256; }
	return true;
}

cublasHandle_t blas(int device)
{
	std::lock_guard<std::mutex> lk(mu);
	cublasHandle_t &h = handles[device];
	if (!h && cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { h = nullptr; skein_dev_oom_note(); }
	return h;
}

}   // namespace

/* frees the scratch buffers and cuBLAS handles of every device (the plugin's shutdown, before its backends are freed: no run is in flight) */
extern "C" void skein_vision_shutdown(void)
{
	std::lock_guard<std::mutex> lk(mu);
	int cur = 0;
	const bool had = cudaGetDevice(&cur) == cudaSuccess;
	for (auto &e : bufs) if (e.second.first && cudaSetDevice(e.first.first) == cudaSuccess) cudaFree(e.second.first);
	for (auto &r : retired) if (cudaSetDevice(r.first) == cudaSuccess) cudaFree(r.second);
	for (auto &h : handles) if (h.second && cudaSetDevice(h.first) == cudaSuccess) cublasDestroy(h.second);
	bufs.clear(); retired.clear(); handles.clear();
	if (had) cudaSetDevice(cur);
	cudaGetLastError();
}

namespace {

/* Float32 to BFloat16, to nearest (ties to even); a NaN stays a quiet NaN */
__device__ __forceinline__ uint16_t to_bf16(float f)
{
	const uint32_t u = __float_as_uint(f);
	if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 64u);
	return (uint16_t)((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

struct ConvGeom { int C, H, W, KH, KW, sh, sw, ph, pw, dh, dw, Wo; };

/* the columns of the output positions p0 .. p0 + Mb of one sample x [C][H][W]: a [k Mb + (p - p0)], k = (c KH + i) KW + j, in the 16-bit dtype */
template <bool BF> __global__ void vis_im2col(const float *x, uint16_t *a, int64_t Mb, int64_t p0, int64_t n, ConvGeom g)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int k = (int)(idx / Mb);
	const int64_t p = idx % Mb + p0;
	const int oh = (int)(p / g.Wo), ow = (int)(p % g.Wo);
	const int kk = g.KH * g.KW, c = k / kk, r = k % kk, i = r / g.KW, j = r % g.KW;
	const int ih = oh * g.sh - g.ph + i * g.dh, iw = ow * g.sw - g.pw + j * g.dw;
	const float v = ih >= 0 && ih < g.H && iw >= 0 && iw < g.W ? x[((int64_t)c * g.H + ih) * g.W + iw] : 0.0f;
	a[idx] = BF ? to_bf16(v) : __half_as_ushort(__float2half(v));
}

/* (widen round 11) the same columns in Float32, for a Float32 weight */
__global__ void vis_im2col_f32(const float *x, float *a, int64_t Mb, int64_t p0, int64_t n, ConvGeom g)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int k = (int)(idx / Mb);
	const int64_t p = idx % Mb + p0;
	const int oh = (int)(p / g.Wo), ow = (int)(p % g.Wo);
	const int kk = g.KH * g.KW, c = k / kk, r = k % kk, i = r / g.KW, j = r % g.KW;
	const int ih = oh * g.sh - g.ph + i * g.dh, iw = ow * g.sw - g.pw + j * g.dw;
	a[idx] = ih >= 0 && ih < g.H && iw >= 0 && iw < g.W ? x[((int64_t)c * g.H + ih) * g.W + iw] : 0.0f;
}

/* (widen round 11) the columns of whole samples, side by side: a [s][k][p] of samples x [s][C][H][W]; (widen round 13) in Float32 (T float) or
 * the 16-bit dtype (T uint16_t: BFloat16 when BF, else Float16) */
template <typename T, bool BF> __global__ void vis_im2col_s(const float *x, T *a, int64_t K, int64_t M, int64_t n, ConvGeom g)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int64_t s = idx / (K * M), r = idx % (K * M), p = r % M;
	const int k = (int)(r / M);
	const int oh = (int)(p / g.Wo), ow = (int)(p % g.Wo);
	const int kk = g.KH * g.KW, c = k / kk, q = k % kk, i = q / g.KW, j = q % g.KW;
	const int ih = oh * g.sh - g.ph + i * g.dh, iw = ow * g.sw - g.pw + j * g.dw;
	const float v = ih >= 0 && ih < g.H && iw >= 0 && iw < g.W ? x[((s * g.C + c) * (int64_t)g.H + ih) * g.W + iw] : 0.0f;
	if constexpr (sizeof(T) == 4) a[idx] = v;
	else a[idx] = BF ? to_bf16(v) : __half_as_ushort(__float2half(v));
}

/* y [rows][O][M] = bias [O] in every position */
__global__ void vis_fill_bias(float *y, const float *bias, int64_t M, int O, int64_t n)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) y[idx] = bias[(idx / M) % O];
}

unsigned blocks(int64_t n, int per = 256) { return (unsigned)((n + per - 1) / per); }

int conv2d(ggml_backend_cuda_context *ctx, const VisOp &o, const float *x, const void *w, const float *bias, float *y)
{
	cudaStream_t st = ctx->stream();
	const bool f32 = o.wtype == VIS_W_F32;
	const int64_t K = o.C * o.KH * o.KW, M = o.Ho * o.Wo, es = f32 ? 4 : 2;
	/* (widen round 11) a 1 x 1 convolution of stride 1 without padding: the sample is its own columns ([C][H W]), no staging */
	const bool direct = f32 && o.KH == 1 && o.KW == 1 && o.sh == 1 && o.sw == 1 && o.ph == 0 && o.pw == 0;
	const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(o.Ho, (int64_t)(STAGE_BYTES / es) / std::max<int64_t>(1, K * o.Wo)));
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	void *a = at[0];
	cublasHandle_t h = blas(ctx->device);
	if ((!a && !direct) || !h || cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	const ConvGeom g = { (int)o.C, (int)o.H, (int)o.W, (int)o.KH, (int)o.KW, (int)o.sh, (int)o.sw, (int)o.ph, (int)o.pw, (int)o.dh, (int)o.dw, (int)o.Wo };
	const cudaDataType wt = f32 ? CUDA_R_32F : o.wtype == VIS_W_BF16 ? CUDA_R_16BF : CUDA_R_16F;
	const cublasComputeType_t ct = f32 && !o.exact ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
	const float one = 1.0f, beta = bias ? 1.0f : 0.0f;
	if (bias) vis_fill_bias<<<blocks(o.N * o.O * M), 256, 0, st>>>(y, bias, M, (int)o.O, o.N * o.O * M);
	if (direct) {   /* y_n [O][M] = w [O][C] x_n [C][M], every sample at once (column-major: y_n^T = x_n^T w^T) */
		if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, (int)M, (int)o.O, (int)K, &one, x, CUDA_R_32F, (int)M, K * M, w, CUDA_R_32F, (int)K, 0, &beta, y, CUDA_R_32F,
		                               (int)M, o.O * M, (int)o.N, ct, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) return 1;
		return 0;
	}
	if (K * M <= (int64_t)(STAGE_BYTES / es)) {   /* (widen round 11) whole samples' columns side by side, one batched product per group of them; (widen round 13)
		                                           * in the 16-bit dtype too (a band of rows a sample was a product per sample: a training step's BFloat16 convolutions) */
		const int64_t G = std::min<int64_t>(o.N, (int64_t)(STAGE_BYTES / es) / (K * M));   /* (need[0] holds G samples' columns) */
		for (int64_t n0 = 0; n0 < o.N; n0 += G) {
			const int64_t gn = std::min(G, o.N - n0);
			const float *xn = x + n0 * o.C * o.H * o.W;
			if (f32) vis_im2col_s<float, false><<<blocks(gn * K * M), 256, 0, st>>>(xn, (float *)a, K, M, gn * K * M, g);
			else if (o.wtype == VIS_W_BF16) vis_im2col_s<uint16_t, true><<<blocks(gn * K * M), 256, 0, st>>>(xn, (uint16_t *)a, K, M, gn * K * M, g);
			else vis_im2col_s<uint16_t, false><<<blocks(gn * K * M), 256, 0, st>>>(xn, (uint16_t *)a, K, M, gn * K * M, g);
			if (cublasGemmStridedBatchedEx(h, CUBLAS_OP_N, CUBLAS_OP_N, (int)M, (int)o.O, (int)K, &one, a, wt, (int)M, K * M, w, wt, (int)K, 0, &beta, y + n0 * o.O * M,
			                               CUDA_R_32F, (int)M, o.O * M, (int)gn, ct, f32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
		}
		return 0;
	}
	for (int64_t n = 0; n < o.N; n++) {
		const float *xn = x + n * o.C * o.H * o.W;
		for (int64_t r0 = 0; r0 < o.Ho; r0 += rows) {
			const int64_t Mb = std::min(rows, o.Ho - r0) * o.Wo, cnt = K * Mb;
			if (f32) vis_im2col_f32<<<blocks(cnt), 256, 0, st>>>(xn, (float *)a, Mb, r0 * o.Wo, cnt, g);
			else if (o.wtype == VIS_W_BF16) vis_im2col<true><<<blocks(cnt), 256, 0, st>>>(xn, (uint16_t *)a, Mb, r0 * o.Wo, cnt, g);
			else vis_im2col<false><<<blocks(cnt), 256, 0, st>>>(xn, (uint16_t *)a, Mb, r0 * o.Wo, cnt, g);
			if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, (int)Mb, (int)o.O, (int)K, &one, a, wt, (int)Mb, w, wt, (int)K, &beta, y + n * o.O * M + r0 * o.Wo, CUDA_R_32F,
			                 (int)M, ct, f32 ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
		}
	}
	return 0;
}

/* ---- a product of many rows with a 16-bit weight: y [R][O] = x [R][K] w [O][K]^T. The rows staged in the weight's dtype (a band at a time,
 * the staging bound), cuBLAS's product with 16-bit operands and a Float32 result written where it belongs (ggml-cuda's own path converts the
 * activation, multiplies into Float16 and converts back) */
template <bool BF> __global__ void vis_to16(const float *x, uint16_t *a, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) a[i] = BF ? to_bf16(x[i]) : __half_as_ushort(__float2half(x[i]));
}

/* (sums16, option f16_sums: the product summed in Float16, cuBLAS's COMPUTE_16F, about twice the throughput of Float32 sums on tensor cores;
 * the Float16 result in scratch memory, then converted: a looser contract, see NOTES.md) */
__global__ void vis_from16(const __half *h, float *y, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = __half2float(h[i]);
}

/* Rb rows of x [Rb][K] staged for the product's 16-bit weight: BFloat16 as it is (Float32's range); Float16 scaled per row by a power of two
 * (scale16.cuh), the Float32 result of each row to be multiplied by sc[row] afterwards: returns whether it is (not with Float16 sums, a looser
 * contract: its partial sums would leave Float16's range scaled up, see NOTES.md) */
static bool stage_f16(const VisOp &o, cudaStream_t st, const float *x, uint16_t *a, float *sc, int64_t Rb, int64_t K)
{
	if (o.wtype == VIS_W_BF16) vis_to16<true><<<blocks(Rb * K), 256, 0, st>>>(x, a, Rb * K);
	else if (o.sums16) vis_to16<false><<<blocks(Rb * K), 256, 0, st>>>(x, a, Rb * K);
	else { skein_row_scale16<<<(unsigned)Rb, 256, 0, st>>>(x, (__half *)a, sc, K); return true; }
	return false;
}

/* the product of a band of rows into c (Float32, or Float16 with Float16 sums) */
static bool vis_gemm_rows(cublasHandle_t h, const VisOp &o, const void *w, const uint16_t *a, int64_t Rb, void *c)
{
	const cudaDataType wt = o.wtype == VIS_W_BF16 ? CUDA_R_16BF : CUDA_R_16F;
	const float one = 1.0f, zero = 0.0f;
	const __half hone = __float2half(1.0f), hzero = __float2half(0.0f);
	/* (column-major: w is K x O, the staged rows K x Rb, the result O x Rb) */
	if (o.sums16) return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)o.O, (int)Rb, (int)o.C, &hone, w, wt, (int)o.C, a, wt, (int)o.C, &hzero, c, CUDA_R_16F, (int)o.O,
	                                  CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
	return cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)o.O, (int)Rb, (int)o.C, &one, w, wt, (int)o.C, a, wt, (int)o.C, &zero, c, CUDA_R_32F, (int)o.O,
	                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) == CUBLAS_STATUS_SUCCESS;
}

int linear(ggml_backend_cuda_context *ctx, const VisOp &o, const float *x, const void *w, float *y)
{
	cudaStream_t st = ctx->stream();
	const int64_t R = o.N, K = o.C, rows = std::max<int64_t>(1, std::min<int64_t>(R, (int64_t)(STAGE_BYTES / 2) / std::max<int64_t>(1, std::max(K, o.O))));
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	uint16_t *a = (uint16_t *)at[0];
	__half *h16 = (__half *)at[3];
	float *sc = (float *)at[4];   /* (the rows' scales: stage_f16) */
	cublasHandle_t h = blas(ctx->device);
	if (!a || !sc || (o.sums16 && !h16) || !h || cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	for (int64_t r0 = 0; r0 < R; r0 += rows) {
		const int64_t Rb = std::min(rows, R - r0);
		const bool scaled = stage_f16(o, st, x + r0 * K, a, sc, Rb, K);
		if (!vis_gemm_rows(h, o, w, a, Rb, o.sums16 ? (void *)h16 : (void *)(y + r0 * o.O))) return 1;
		if (scaled) skein_row_unscale<<<blocks(Rb * o.O), 256, 0, st>>>(y + r0 * o.O, sc, o.O, Rb * o.O);
		if (o.sums16) vis_from16<<<blocks(Rb * o.O), 256, 0, st>>>(h16, y + r0 * o.O, Rb * o.O);
	}
	return 0;
}

/* GEGLU of one product: h = x w^T + b [R][2 D]; y [R][D] = h[:, :D] gelu(h[:, D:]) (gelu by erf). The product of a band of rows into scratch
 * memory (never the graph's: 2 D values a row are made, D kept), then one pass */
template <typename HT> __global__ void vis_geglu(const HT *h, const float *b, float *y, int D, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const int64_t r = i / D;
	const int j = (int)(i - r * D);
	const float a = (float)h[r * 2 * D + j] + (b ? b[j] : 0.0f), v = (float)h[r * 2 * D + D + j] + (b ? b[D + j] : 0.0f);
	y[i] = a * (0.5f * v * (1.0f + erff(v * 0.70710678118654752f)));
}

int geglu(ggml_backend_cuda_context *ctx, const VisOp &o, const float *x, const void *w, const float *bias, float *y)
{
	cudaStream_t st = ctx->stream();
	const int64_t R = o.N, K = o.C, D = o.O / 2;
	const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(R, (int64_t)(STAGE_BYTES / 4) / std::max<int64_t>(1, std::max(K, o.O))));
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	uint16_t *a = (uint16_t *)at[0];
	float *h = (float *)at[3];
	float *sc = (float *)at[4];
	cublasHandle_t bh = blas(ctx->device);
	if (!a || !h || !sc || !bh || cublasSetStream(bh, st) != CUBLAS_STATUS_SUCCESS) return 1;
	for (int64_t r0 = 0; r0 < R; r0 += rows) {
		const int64_t Rb = std::min(rows, R - r0);
		const bool scaled = stage_f16(o, st, x + r0 * K, a, sc, Rb, K);
		if (!vis_gemm_rows(bh, o, w, a, Rb, h)) return 1;
		if (scaled) skein_row_unscale<<<blocks(Rb * o.O), 256, 0, st>>>(h, sc, o.O, Rb * o.O);   /* (before the bias: it is not scaled) */
		if (o.sums16) vis_geglu<__half><<<blocks(Rb * D), 256, 0, st>>>((const __half *)h, bias, y + r0 * D, (int)D, Rb * D);
		else vis_geglu<float><<<blocks(Rb * D), 256, 0, st>>>(h, bias, y + r0 * D, (int)D, Rb * D);
	}
	return 0;
}

/* ---- conv2d without the staged columns: the implicit product on the tensor cores -----------------------------------------------------------
 * y[o, p] = sum over (channel, tap) of w[o, c, tap] x[c, pixel(p, tap)]. A block computes 32 MO output channels at 8 x 8 or 16 x 16 output positions (its
 * warps: 2 halves of the channels x groups of 4 rows x 8 columns; a warp 16 MO channels x 4 rows of 8 positions: MO x 4 result tiles of an m16n8k16
 * product, Float32). The sum runs over the input channels 16 at a time: for each such block of channels the pixels the 64 positions read
 * (their patch of the input: (7 stride + (K - 1) dilation + 1)^2 pixels, zeros outside the image) are read once and staged in shared memory
 * in the weight's 16-bit dtype, [pixel][16 channels], and the block's weights [channel o][tap][16 channels] (the weight repacked so when the
 * plan is made: backend.cpp, conv_packed()). A tap's product then reads its B operand (16 channels x 8 positions) straight from the staged
 * pixels of those positions shifted by the tap, and its A operand (16 output channels x 16 channels) from the staged weights: nothing of
 * the column matrix exists in memory, and each input value is converted once per block instead of once per tap. Rows are padded so that a
 * warp's 32 loads fall in 32 banks (pixels: 24 halves; weights: 16 taps + 8). The bias is added when the result is written. */
constexpr int CV_PIX = 324, CV_TAPS = 9, CV_XR = 24;

struct ConvArgs {
	const float *x; const uint16_t *w; const float *bias; float *y;
	int C, H, W, O, KH, KW, sh, sw, ph, pw, dh, dw, Ho, Wo;
	int CB, PWID, PHGT, obl, rbl, cbl;   /* blocks of 16 channels; the patch; the grid: channel blocks, row blocks, column blocks per sample */
};

template <bool BF> __device__ __forceinline__ void cv_mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1)
{
	if (BF) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
	else asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	                  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool BF, int MO, int TL> __global__ void __launch_bounds__(TL * TL * 2) vis_conv_mma(const ConvArgs a)
{
	constexpr int NT = TL * TL * 2;   /* threads: 2 halves of the channels x TL / 8 columns of 8 positions x TL / 4 groups of 4 rows, a warp each */
	const int T = a.KH * a.KW, WR = 16 * T + 8;   /* (a staged weight row: its taps' 16 channels, padded) */
	const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4, wo = warp % 2, wc = warp / 2 % (TL / 8), wp = warp / 2 / (TL / 8);
	int bi = blockIdx.x;
	const int cb0 = bi % a.cbl; bi /= a.cbl;
	const int rb0 = bi % a.rbl; bi /= a.rbl;
	const int ob = bi % a.obl, n = bi / a.obl;
	const int o0 = ob * 32 * MO, oh0 = rb0 * TL, ow0 = cb0 * TL, ih0 = oh0 * a.sh - a.ph, iw0 = ow0 * a.sw - a.pw;
	const int npix = a.PWID * a.PHGT;
	const float *x = a.x + (int64_t)n * a.C * a.H * a.W;
	__shared__ __align__(16) uint16_t xs[CV_PIX * CV_XR];
	__shared__ __align__(16) uint16_t ws[32 * MO * (16 * CV_TAPS + 8)];
	float acc[MO][4][4];
#pragma unroll
	for (int m = 0; m < MO; m++)
#pragma unroll
		for (int q = 0; q < 4; q++) acc[m][q][0] = acc[m][q][1] = acc[m][q][2] = acc[m][q][3] = 0.0f;
	const int64_t wrow = (int64_t)a.CB * T * 16;   /* halves of one output channel of the packed weight */
	/* what a thread stages is the same for every block of channels: pixels threadIdx.x, + NT, ... of the patch (their place in x, or outside),
	 * and of the weights the 16-byte parts threadIdx.x / (32 MO), + NT / (32 MO), ... of output channel threadIdx.x % (32 MO) */
	const int64_t plane = (int64_t)a.H * a.W;
	constexpr int NPX = (CV_PIX + NT - 1) / NT;
	int64_t xoff[NPX];
#pragma unroll
	for (int u = 0; u < NPX; u++) {
		const int pix = threadIdx.x + NT * u, ih = ih0 + pix / a.PWID, iw = iw0 + pix % a.PWID;
		xoff[u] = pix < npix && ih >= 0 && ih < a.H && iw >= 0 && iw < a.W ? (int64_t)ih * a.W + iw : -1;
	}
	const int so = threadIdx.x % (32 * MO), sp0 = threadIdx.x / (32 * MO), spn = NT / (32 * MO);
	const uint16_t *wsrc = a.w + (int64_t)(o0 + so) * wrow;
	uint16_t *wdst = &ws[so * WR];
	/* the staged operands of this thread's products: the weights' rows g and g + 8 of each of its MO tiles, the pixels of its 4 rows of positions */
	const uint32_t *wa[MO][2];
#pragma unroll
	for (int m = 0; m < MO; m++) { wa[m][0] = (const uint32_t *)&ws[(wo * 16 * MO + m * 16 + g) * WR + 2 * t]; wa[m][1] = (const uint32_t *)&ws[(wo * 16 * MO + m * 16 + g + 8) * WR + 2 * t]; }
	const uint32_t *xb[4];
#pragma unroll
	for (int q = 0; q < 4; q++) xb[q] = (const uint32_t *)&xs[((wp * 4 + q) * a.sh * a.PWID + (wc * 8 + g) * a.sw) * CV_XR + 2 * t];
	const int tapx = a.dw * CV_XR / 2, tapy = (a.dh * a.PWID - a.KW * a.dw) * CV_XR / 2;   /* (in loads of 4 bytes: a tap to the right; the next row of taps) */
	for (int cb = 0; cb < a.CB; cb++) {
		__syncthreads();
		const int cn = min(16, a.C - cb * 16);
		const float *xc = x + (int64_t)cb * 16 * plane;
#pragma unroll
		for (int u = 0; u < NPX; u++) {
			const int pix = threadIdx.x + NT * u;
			if (pix >= npix) break;
			uint16_t *d = &xs[pix * CV_XR];
#pragma unroll
			for (int c = 0; c < 16; c++) {
				const float v = xoff[u] >= 0 && c < cn ? xc[c * plane + xoff[u]] : 0.0f;
				d[c] = BF ? to_bf16(v) : __half_as_ushort(__float2half(v));
			}
		}
		const uint16_t *wc = wsrc + (int64_t)cb * T * 16;
		for (int part = sp0; part < 2 * T; part += spn) *(uint4 *)&wdst[part * 8] = *(const uint4 *)(wc + part * 8);
		__syncthreads();
		int xo = 0, wof = 0;
		for (int ti = 0; ti < a.KH; ti++, xo += tapy) {
			for (int tj = 0; tj < a.KW; tj++, xo += tapx, wof += 8) {
				uint32_t af[MO][4];
#pragma unroll
				for (int m = 0; m < MO; m++) { af[m][0] = wa[m][0][wof]; af[m][1] = wa[m][1][wof]; af[m][2] = wa[m][0][wof + 4]; af[m][3] = wa[m][1][wof + 4]; }
#pragma unroll
				for (int q = 0; q < 4; q++) {   /* output row wp 4 + q of the tile, its 8 positions: column g */
					const uint32_t b0 = xb[q][xo], b1 = xb[q][xo + 4];
#pragma unroll
					for (int m = 0; m < MO; m++) cv_mma<BF>(acc[m][q], af[m], b0, b1);
				}
			}
		}
	}
	/* acc[m][q]: output channels o0 + wo 16 MO + m 16 + g (values 0, 1) and + 8 (values 2, 3), row oh0 + wp 4 + q, columns ow0 + 2 t (+ 1) */
	float *y = a.y + (int64_t)n * a.O * a.Ho * a.Wo;
	const int ow = ow0 + wc * 8 + 2 * t;
#pragma unroll
	for (int m = 0; m < MO; m++)
#pragma unroll
		for (int e = 0; e < 2; e++) {
			const int o = o0 + wo * 16 * MO + m * 16 + g + 8 * e;
			if (o >= a.O) continue;
			const float bv = a.bias ? a.bias[o] : 0.0f;
#pragma unroll
			for (int q = 0; q < 4; q++) {
				const int oh = oh0 + wp * 4 + q;
				if (oh >= a.Ho) continue;
				float *d = y + ((int64_t)o * a.Ho + oh) * a.Wo + ow;
				if (ow < a.Wo) d[0] = acc[m][q][2 * e] + bv;
				if (ow + 1 < a.Wo) d[1] = acc[m][q][2 * e + 1] + bv;
			}
		}
}

int conv2d_mma(ggml_backend_cuda_context *ctx, const VisOp &o, const float *x, const void *w, const float *bias, float *y)
{
	ConvArgs a;
	a.x = x; a.w = (const uint16_t *)w; a.bias = bias; a.y = y;
	a.C = (int)o.C; a.H = (int)o.H; a.W = (int)o.W; a.O = (int)o.O; a.KH = (int)o.KH; a.KW = (int)o.KW; a.sh = (int)o.sh; a.sw = (int)o.sw; a.ph = (int)o.ph; a.pw = (int)o.pw;
	a.dh = (int)o.dh; a.dw = (int)o.dw; a.Ho = (int)o.Ho; a.Wo = (int)o.Wo;
	a.CB = (int)((o.C + 15) / 16);
	/* the tile of output positions a block computes: 16 x 16 where the output has that many tiles' worth and the patch fits (a block's weights
	 * and pixels are read from memory once per 16 x 16 x 64 results, not per 8 x 8 x 64), else 8 x 8 */
	const int MO = o.O <= 32 ? 1 : 2;
	const int TL = o.Ho >= 32 && o.Wo >= 32 && (15 * o.sw + (o.KW - 1) * o.dw + 1) * (15 * o.sh + (o.KH - 1) * o.dh + 1) <= CV_PIX ? 16 : 8;
	a.PWID = (int)((TL - 1) * o.sw + (o.KW - 1) * o.dw + 1); a.PHGT = (int)((TL - 1) * o.sh + (o.KH - 1) * o.dh + 1);
	a.obl = (int)((o.O + 32 * MO - 1) / (32 * MO)); a.rbl = (int)((o.Ho + TL - 1) / TL); a.cbl = (int)((o.Wo + TL - 1) / TL);
	const int64_t nblocks = o.N * a.obl * a.rbl * a.cbl;
	if (nblocks > INT32_MAX) return 1;
	cudaStream_t st = ctx->stream();
	const unsigned nb = (unsigned)nblocks, nt = TL * TL * 2;
	switch ((o.wtype == VIS_W_BF16 ? 4 : 0) + (MO == 2 ? 2 : 0) + (TL == 16 ? 1 : 0)) {
	case 0: vis_conv_mma<false, 1, 8><<<nb, nt, 0, st>>>(a); break;
	case 1: vis_conv_mma<false, 1, 16><<<nb, nt, 0, st>>>(a); break;
	case 2: vis_conv_mma<false, 2, 8><<<nb, nt, 0, st>>>(a); break;
	case 3: vis_conv_mma<false, 2, 16><<<nb, nt, 0, st>>>(a); break;
	case 4: vis_conv_mma<true, 1, 8><<<nb, nt, 0, st>>>(a); break;
	case 5: vis_conv_mma<true, 1, 16><<<nb, nt, 0, st>>>(a); break;
	case 6: vis_conv_mma<true, 2, 8><<<nb, nt, 0, st>>>(a); break;
	default: vis_conv_mma<true, 2, 16><<<nb, nt, 0, st>>>(a); break;
	}
	return 0;
}


/* block (span, chunk): the sum of the chunk's values (mean == nullptr), or of their squared distances to the span's mean, into part[span nchunks + chunk] */
__global__ void vis_gn_partial(const float *x, const double *mean, double *part, int64_t L, int nchunks)
{
	const int64_t span = blockIdx.x / nchunks, chunk = blockIdx.x % nchunks;
	const float *xs = x + span * L;
	const float m = mean ? (float)mean[span] : 0.0f;
	const int64_t lo = chunk * GN_CHUNK + (int64_t)threadIdx.x * GN_PER_THREAD, hi = min(lo + GN_PER_THREAD, L);
	float acc = 0.0f;
	if (mean) for (int64_t i = lo; i < hi; i++) { const float d = xs[i] - m; acc += d * d; }
	else for (int64_t i = lo; i < hi; i++) acc += xs[i];
	double s = acc;
	for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
	__shared__ double ws[GN_THREADS / 32];
	if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = s;
	__syncthreads();
	if (threadIdx.x == 0) {
		double t = 0;
		for (int q = 0; q < GN_THREADS / 32; q++) t += ws[q];
		part[blockIdx.x] = t;
	}
}

/* per span: its partial sums in order, divided by its length: the mean, or (var: with eps) 1 / sqrt(variance + eps) */
__global__ void vis_gn_finish(const double *part, double *out, int nchunks, int64_t L, int nspans, bool var, float eps)
{
	const int span = blockIdx.x * blockDim.x + threadIdx.x;
	if (span >= nspans) return;
	double t = 0;
	for (int q = 0; q < nchunks; q++) t += part[(int64_t)span * nchunks + q];
	t /= (double)L;
	out[span] = var ? 1.0 / sqrt((double)(float)t + (double)eps) : t;
}

/* y = (x - mean[span]) rstd[span] w[c] + b[c], through silu or not; x [N][C][S], a span C / G channels of a sample */
__global__ void vis_gn_apply(const float *x, float *y, const double *mean, const double *rstd, const float *w, const float *b, int64_t S, int C, int cg, int64_t n, bool silu)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int64_t plane = idx / S;
	const int c = (int)(plane % C);
	const int64_t span = plane / cg;
	float v = (x[idx] - (float)mean[span]) * (float)rstd[span];
	if (w) v *= w[c];
	if (b) v += b[c];
	if (silu) v = v / (1.0f + expf(-v));
	y[idx] = v;
}

int group_norm(ggml_backend_cuda_context *ctx, const VisOp &o, const float *x, const float *w, const float *b, float *y)
{
	cudaStream_t st = ctx->stream();
	const int cg = (int)(o.C / o.G);
	const int64_t L = cg * o.S, nspans = o.N * o.G, n = o.N * o.C * o.S;
	const int nchunks = (int)((L + GN_CHUNK - 1) / GN_CHUNK);
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	double *part = (double *)at[1];
	double *stats = (double *)at[2];
	if (!part || !stats) return 1;
	double *mean = stats, *rstd = stats + nspans;
	vis_gn_partial<<<(unsigned)(nspans * nchunks), GN_THREADS, 0, st>>>(x, nullptr, part, L, nchunks);
	vis_gn_finish<<<blocks(nspans), 256, 0, st>>>(part, mean, nchunks, L, (int)nspans, false, 0.0f);
	vis_gn_partial<<<(unsigned)(nspans * nchunks), GN_THREADS, 0, st>>>(x, mean, part, L, nchunks);
	vis_gn_finish<<<blocks(nspans), 256, 0, st>>>(part, rstd, nchunks, L, (int)nspans, true, o.eps);
	vis_gn_apply<<<blocks(n), 256, 0, st>>>(x, y, mean, rstd, w, b, o.S, (int)o.C, cg, n, o.silu);
	return 0;
}

/* layer_norm: a warp a row x [D]: its mean, its centred mean of squares (as the decomposition: no cancellation of a large mean), then
 * (x - mean) rsqrt(var + eps) w + b. The sums: Float32 within a thread's values, double across the warp */
__global__ void vis_layer_norm(const float *x, float *y, const float *w, const float *b, int D, int64_t rows, float eps)
{
	const int64_t row = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
	if (row >= rows) return;
	const int lane = threadIdx.x % 32;
	const float *xr = x + row * D;
	float acc = 0.0f;
	for (int i = lane; i < D; i += 32) acc += xr[i];
	double s = acc;
	for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
	const float mean = (float)(s / D);
	acc = 0.0f;
	for (int i = lane; i < D; i += 32) { const float d = xr[i] - mean; acc += d * d; }
	s = acc;
	for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
	const float rstd = 1.0f / sqrtf((float)(s / D) + eps);
	float *yr = y + row * D;
	for (int i = lane; i < D; i += 32) {
		float v = (xr[i] - mean) * rstd;
		if (w) v *= w[i];
		if (b) v += b[i];
		yr[i] = v;
	}
}

/* the same for rows of at most 32 NV values: a lane's NV values read once and kept (the row is read from memory once, not three times) */
template <int NV> __global__ void vis_layer_norm_kept(const float *x, float *y, const float *w, const float *b, int D, int64_t rows, float eps, nv_bfloat16 *y16, bool only)
{
	const int64_t row = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
	if (row >= rows) return;
	const int lane = threadIdx.x % 32;
	const float *xr = x + row * D;
	float v[NV], acc = 0.0f;
#pragma unroll
	for (int j = 0; j < NV; j++) { const int i = lane + 32 * j; v[j] = i < D ? xr[i] : 0.0f; acc += v[j]; }
	double s = acc;
	for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
	const float mean = (float)(s / D);
	acc = 0.0f;
#pragma unroll
	for (int j = 0; j < NV; j++) { v[j] -= mean; if (lane + 32 * j < D) acc += v[j] * v[j]; }
	s = acc;
	for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
	const float rstd = 1.0f / sqrtf((float)(s / D) + eps);
	float *yr = y + row * D;
#pragma unroll
	for (int j = 0; j < NV; j++) {
		const int i = lane + 32 * j;
		if (i >= D) break;
		float r = v[j] * rstd;
		if (w) r *= w[i];
		if (b) r += b[i];
		if (y16) y16[row * D + i] = __float2bfloat16(r);
		if (!only) yr[i] = r;
	}
}

/* (widen round 13) layer_norm's gradients. A warp a row: its mean and rstd again (as the forward's), then with g = dy w and xh = (x - mean) rstd,
 * dx = rstd (g - mean(g) - xh mean(g xh)); the row's mean and rstd kept for the column sums. Then dweight = sum over the rows of dy xh and
 * dbias of dy: a thread a column and band of LNG_ROWS rows (Float32), the bands' partial sums in double, added in their order (the same result on
 * every run). The gradient of the decomposition was about ten passes over [rows, D] and as many full-size values */
__device__ __forceinline__ float warp_sum(float v) { for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off); return v; }
/* (compiler 4) K: a lane's values of the row (D <= 32 K) kept in registers, read once; the sums in Float32, as torch's. K 0: any D, read again */
/* (compiler 4) an epilogue's addend at element i: Float32, or BFloat16 (a16); none: 0 */
__device__ __forceinline__ float epi_at(const void *ad, bool a16, int64_t i) { return !ad ? 0.0f : a16 ? __bfloat162float(((const __nv_bfloat16 *)ad)[i]) : ((const float *)ad)[i]; }
template <int K> __global__ void vis_ln_grad_rows(const float *dy, const float *x, const float *w, float *dx, float *stats, int D, int64_t rows, float eps, const void *ad, bool a16)
{
	const int64_t row = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
	if (row >= rows) return;
	const int lane = threadIdx.x % 32;
	const float *xr = x + row * D, *dr = dy + row * D;
	float *o = dx + row * D;
	if (K > 0) {
		float xv[K > 0 ? K : 1], gv[K > 0 ? K : 1];
		float acc = 0.0f;
#pragma unroll
		for (int k = 0; k < K; k++) { const int i = lane + 32 * k; xv[k] = i < D ? xr[i] : 0.0f; gv[k] = i < D ? dr[i] * w[i] : 0.0f; acc += xv[k]; }
		const float mean = warp_sum(acc) / D;
		acc = 0.0f;
#pragma unroll
		for (int k = 0; k < K; k++) { const float d = lane + 32 * k < D ? xv[k] - mean : 0.0f; acc += d * d; }
		const float rstd = rsqrtf(warp_sum(acc) / D + eps);
		float a = 0.0f, b = 0.0f;
#pragma unroll
		for (int k = 0; k < K; k++) { xv[k] = (xv[k] - mean) * rstd; a += gv[k]; b += lane + 32 * k < D ? gv[k] * xv[k] : 0.0f; }
		const float ma = warp_sum(a) / D, mb = warp_sum(b) / D;
#pragma unroll
		for (int k = 0; k < K; k++) { const int i = lane + 32 * k; if (i < D) o[i] = rstd * (gv[k] - ma - xv[k] * mb) + epi_at(ad, a16, row * D + i); }
		if (lane == 0) { stats[2 * row] = mean; stats[2 * row + 1] = rstd; }
		return;
	}
	float acc = 0.0f;
	for (int i = lane; i < D; i += 32) acc += xr[i];
	const float mean = warp_sum(acc) / D;
	acc = 0.0f;
	for (int i = lane; i < D; i += 32) { const float d = xr[i] - mean; acc += d * d; }
	const float rstd = rsqrtf(warp_sum(acc) / D + eps);
	float a = 0.0f, b = 0.0f;
	for (int i = lane; i < D; i += 32) { const float g = dr[i] * w[i]; a += g; b += g * ((xr[i] - mean) * rstd); }
	const float ma = warp_sum(a) / D, mb = warp_sum(b) / D;
	for (int i = lane; i < D; i += 32) o[i] = rstd * (dr[i] * w[i] - ma - (xr[i] - mean) * rstd * mb) + epi_at(ad, a16, row * D + i);
	if (lane == 0) { stats[2 * row] = mean; stats[2 * row + 1] = rstd; }
}

/* (compiler 4) rms_norm_grad's dw alone (its dx a generated kernel's): each row's rstd, then the column sums of dy x rstd per band of LNG_ROWS
 * rows (vis_ln_grad_finish adds the bands), dy and x Float32 or BFloat16 (io16 1, 2) read as they are, as torch's weight gradient reads them.
 * ggml's was the product of dy and rms_norm(x) widened, its transposed copy and a sum of rows */
__device__ __forceinline__ float ld1(const void *p, bool bf, int64_t i) { return bf ? __bfloat162float(((const __nv_bfloat16 *)p)[i]) : ((const float *)p)[i]; }
__global__ void vis_rms_dw_rows(const void *x, bool x16, float *stats, int D, int64_t rows, float eps)
{
	const int64_t row = (int64_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
	if (row >= rows) return;
	const int lane = threadIdx.x % 32;
	float acc = 0.0f;
	for (int i = lane; i < D; i += 32) { const float v = ld1(x, x16, row * D + i); acc += v * v; }
	const float s = warp_sum(acc);
	if (lane == 0) { stats[2 * row] = 0.0f; stats[2 * row + 1] = rsqrtf(s / D + eps); }
}
__global__ void vis_rms_dw_cols(const void *dy, const void *x, int io16, const float *stats, float *part, int D, int64_t rows)
{
	const int d = blockIdx.x * blockDim.x + threadIdx.x;
	if (d >= D) return;
	const int64_t r0 = (int64_t)blockIdx.y * LNG_ROWS, r1 = min(rows, r0 + LNG_ROWS);
	float sw = 0.0f;
	for (int64_t r = r0; r < r1; r++) sw += ld1(dy, io16 & 1, r * D + d) * (ld1(x, io16 & 2, r * D + d) * stats[2 * r + 1]);
	part[((int64_t)blockIdx.y * D + d) * 2] = sw;
	part[((int64_t)blockIdx.y * D + d) * 2 + 1] = 0.0f;
}

__global__ void vis_ln_grad_cols(const float *dy, const float *x, const float *stats, float *part, int D, int64_t rows)
{
	const int d = blockIdx.x * blockDim.x + threadIdx.x;
	if (d >= D) return;
	const int64_t r0 = (int64_t)blockIdx.y * LNG_ROWS, r1 = min(rows, r0 + LNG_ROWS);
	float sw = 0.0f, sb = 0.0f;
	for (int64_t r = r0; r < r1; r++) { const float g = dy[r * D + d]; sw += g * ((x[r * D + d] - stats[2 * r]) * stats[2 * r + 1]); sb += g; }
	part[((int64_t)blockIdx.y * D + d) * 2] = sw;
	part[((int64_t)blockIdx.y * D + d) * 2 + 1] = sb;
}

/* the bands' partial sums [P][D][2]: a block per 32 of the 2 D sums, its 8 warps each a slice of the bands, then the warps' sums as a tree (Float32;
 * the same order every run). It was a thread a column over every band in double: 2 D threads, 17 us a call */
__global__ void __launch_bounds__(256) vis_ln_grad_finish(const float *part, float *dw, float *db, int D, int P)
{
	__shared__ float acc8[8][33];
	const int lane = threadIdx.x & 31, g = threadIdx.x >> 5, c = blockIdx.x * 32 + lane;
	float a0 = 0.0f, a1 = 0.0f;
	if (c < 2 * D) {
		const int per = (P + 7) / 8, p0 = g * per, p1 = min(P, p0 + per);
		int p = p0;
		for (; p + 2 <= p1; p += 2) { a0 += part[(int64_t)p * 2 * D + c]; a1 += part[(int64_t)(p + 1) * 2 * D + c]; }
		if (p < p1) a0 += part[(int64_t)p * 2 * D + c];
	}
	acc8[g][lane] = a0 + a1;
	__syncthreads();
	if (g == 0 && c < 2 * D) {
		const float sx = ((acc8[0][lane] + acc8[1][lane]) + (acc8[2][lane] + acc8[3][lane])) + ((acc8[4][lane] + acc8[5][lane]) + (acc8[6][lane] + acc8[7][lane]));
		(c & 1 ? db : dw)[c >> 1] = sx;
	}
}

/* (compiler 4) four values of a BFloat16 or Float32 array at i (aligned: i a multiple of 4, the array 8- or 16-byte aligned), or fewer at its end */
__device__ __forceinline__ void ld4(const void *p, bool bf, int64_t i, int64_t n, float v[4], bool vec)
{
	if (vec && i + 4 <= n) {
		if (bf) { const uint2 u = *(const uint2 *)((const nv_bfloat16 *)p + i); const float2 a = __bfloat1622float2(*(const nv_bfloat162 *)&u.x), b = __bfloat1622float2(*(const nv_bfloat162 *)&u.y); v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y; }
		else { const float4 f = *(const float4 *)((const float *)p + i); v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w; }
		return;
	}
	for (int k = 0; k < 4; k++) v[k] = i + k < n ? (bf ? __bfloat162float(((const nv_bfloat16 *)p)[i + k]) : ((const float *)p)[i + k]) : 0.0f;
}
__device__ __forceinline__ void st4(void *p, bool bf, int64_t i, int64_t n, const float v[4], bool vec)
{
	if (vec && i + 4 <= n) {
		if (bf) { nv_bfloat162 q[2] = { __floats2bfloat162_rn(v[0], v[1]), __floats2bfloat162_rn(v[2], v[3]) }; *(uint2 *)((nv_bfloat16 *)p + i) = *(const uint2 *)q; }
		else *(float4 *)((float *)p + i) = make_float4(v[0], v[1], v[2], v[3]);
		return;
	}
	for (int k = 0; k < 4 && i + k < n; k++) { if (bf) ((nv_bfloat16 *)p)[i + k] = __float2bfloat16(v[k]); else ((float *)p)[i + k] = v[k]; }
}
/* (the arrays' alignment for ld4/st4: 16 bytes for Float32, 8 for BFloat16) */
__host__ __device__ __forceinline__ bool al4(const void *p, bool bf) { return (uintptr_t)p % (bf ? 8 : 16) == 0; }
__host__ __device__ __forceinline__ bool al16(const void *p) { return (uintptr_t)p % 16 == 0; }

/* (widen round 13) gelu's gradient in one pass: dy (Phi(x) + x phi(x)); the tanh form's: dy (0.5 (1 + t) + 0.5 x (1 - t^2) c (1 + 3 k x^2)),
 * t = tanh(c (x + k x^3)). The gradient of the decomposition was about ten passes (erf's own since round 12). (compiler 4) Four values a thread
 * (torch's vectorised kernel), Phi as 0.5 (1 + erf(x / sqrt 2)) */
__device__ __forceinline__ float gelu_d(float v, bool tanh_form)
{
	if (tanh_form) {
		const float c = 0.7978845608028654f, k = 0.044715f, t = tanhf(c * (v + k * v * v * v));
		return 0.5f * (1.0f + t) + 0.5f * v * (1.0f - t * t) * c * (1.0f + 3.0f * k * v * v);
	}
	return 0.5f * (1.0f + erff(v * 0.7071067811865476f)) + v * 0.3989422804014327f * __expf(-0.5f * v * v);
}
__global__ void vis_gelu_grad(const void *dy_, const void *x_, void *dx_, int64_t n, bool tanh_form, int io16, bool vec)
{
	const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
	if (i >= n) return;
	float v[4], g[4], d[4];
	ld4(x_, io16 & 2, i, n, v, vec);
	ld4(dy_, io16 & 1, i, n, g, vec);
	for (int k = 0; k < 4; k++) d[k] = g[k] * gelu_d(v[k], tanh_form);
	st4(dx_, io16 & 4, i, n, d, vec);
}

/* (compiler 4, autocast) gelu of a BFloat16 or Float32 value (io16 2: x BFloat16, 4: the result), in Float32: x Phi(x), or the tanh form
 * 0.5 x (1 + tanh(c (x + k x^3))). ggml's gelu reads Float32 only: a BFloat16 activation was widened and the result rounded, two passes more.
 * Four values a thread */
__global__ void vis_gelu(const void *x_, void *y_, int64_t n, bool tanh_form, int io16, bool vec)
{
	const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
	if (i >= n) return;
	float v[4], y[4];
	ld4(x_, io16 & 2, i, n, v, vec);
	for (int k = 0; k < 4; k++) y[k] = tanh_form ? 0.5f * v[k] * (1.0f + tanhf(0.7978845608028654f * (v[k] + 0.044715f * v[k] * v[k] * v[k]))) : 0.5f * v[k] * (1.0f + erff(v[k] * 0.7071067811865476f));
	st4(y_, io16 & 4, i, n, y, vec);
}

/* (compiler 4) softmax along rows of C: z = x s + m, x Float32 or BFloat16 (io16 2), s one Float32 value on the device (or 1), m an addend
 * (Float32 or BFloat16: m16) broadcast over x's rows (its element strides ms, 0 where broadcast) or none; the result Float32 or BFloat16 (io16 4),
 * statistics in Float32. One warp a row: an online max and sum (each lane's), joined across the warp, then the row again. An attention written
 * out (a product, a scale, a mask, softmax) ran ggml's Float32 softmax after the passes that widened the scores, scaled them and added the mask,
 * and one that rounded the result: the chess model's looks layer, [12, 8192, 832] a layer, 6.4 ms of passes where torch.compile's one kernel
 * takes 1.15. A row of -inf only: NaN, as PyTorch's. y16: a BFloat16 copy of the result too (fuse_bf16_casts()); only: that copy alone */
struct SmArgs { const void *x, *m; const float *s; void *y; nv_bfloat16 *y16; int64_t R, C, ne1, ne2, ms1, ms2, ms3; int io16, m16; bool only; float *st; const float *os; bool os16; };
/* (compiler 4) the row a warp takes: where the mask is read again for every head (broadcast over x's dim 2, not over dim 1: an attention's
 * mask per query, the same for its heads), a query's heads one after the other, so that its mask row is read from L2 and not from memory
 * once a head. In order, the looks layer's [12, 8192, 832] scores read their Float32 mask [8192, 832] 12 times: 327 MB a pass, as much as
 * the scores, the probabilities and dy together */
__device__ __forceinline__ int64_t sm_row(int64_t t, const SmArgs &a)
{
	if (!a.m || a.ms2 != 0 || a.ms1 == 0 || a.ne2 < 2) return t;
	const int64_t i2 = t % a.ne2, rest = t / a.ne2;
	return rest % a.ne1 + a.ne1 * (i2 + a.ne2 * (rest / a.ne1));
}
__device__ __forceinline__ float sm_e(float v, float mx) { return v == -INFINITY ? 0.0f : expf(v - mx); }   /* (-inf: 0, also where the max is -inf) */
__global__ void __launch_bounds__(256) vis_softmax(SmArgs a)
{
	const int lane = threadIdx.x & 31;
	const int64_t r0 = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
	if (r0 >= a.R) return;
	const int64_t r = sm_row(r0, a);
	const int64_t i1 = r % a.ne1, i2 = (r / a.ne1) % a.ne2, i3 = r / (a.ne1 * a.ne2), xo = r * a.C, mo = i1 * a.ms1 + i2 * a.ms2 + i3 * a.ms3;
	const float s = a.s ? *a.s : 1.0f;
	const bool x16 = a.io16 & 2;
	auto z = [&](int64_t c) { float v = epi_at(a.x, x16, xo + c) * s; if (a.m) v += epi_at(a.m, a.m16, mo + c); return v; };
	float mx = -INFINITY, sm = 0.0f;
	for (int64_t c = lane; c < a.C; c += 32) { const float v = z(c); if (v > mx) { sm *= sm_e(mx, v); mx = v; } sm += sm_e(v, mx); }
	for (int o = 16; o; o >>= 1) {
		const float m2 = __shfl_xor_sync(0xffffffffu, mx, o), s2 = __shfl_xor_sync(0xffffffffu, sm, o), M = fmaxf(mx, m2);
		sm = sm * sm_e(mx, M) + s2 * sm_e(m2, M); mx = M;
	}
	const float inv = mx == -INFINITY ? NAN : 1.0f / sm;   /* (a row of -inf: NaN, as PyTorch's) */
	if (a.st && lane == 0) { a.st[2 * r] = mx; a.st[2 * r + 1] = inv; }
	for (int64_t c = lane; c < a.C; c += 32) {
		const float v = z(c), y = sm_e(v, mx) * inv;
		if (a.only) {} else if (a.io16 & 4) ((nv_bfloat16 *)a.y)[xo + c] = __float2bfloat16(y); else ((float *)a.y)[xo + c] = y;
		if (a.y16) a.y16[xo + c] = __float2bfloat16(y);
	}
}
/* 8 values from element e on (16-byte aligned: a BFloat16 load of 16 bytes, two of Float32), and the store */
__device__ __forceinline__ void sm_ld8(const void *p, bool bf, int64_t e, float v[8])
{
	if (bf) {
		const uint4 u = *(const uint4 *)((const nv_bfloat16 *)p + e);
		const nv_bfloat162 *h = (const nv_bfloat162 *)&u;
#pragma unroll
		for (int j = 0; j < 4; j++) { const float2 f = __bfloat1622float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
	} else {
		const float4 a = ((const float4 *)((const float *)p + e))[0], b = ((const float4 *)((const float *)p + e))[1];
		v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
	}
}
__device__ __forceinline__ void sm_st8(void *p, bool bf, int64_t e, const float v[8])
{
	if (bf) {
		uint4 u;
		nv_bfloat162 *h = (nv_bfloat162 *)&u;
#pragma unroll
		for (int j = 0; j < 4; j++) h[j] = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
		*(uint4 *)((nv_bfloat16 *)p + e) = u;
	} else {
		((float4 *)((float *)p + e))[0] = make_float4(v[0], v[1], v[2], v[3]);
		((float4 *)((float *)p + e))[1] = make_float4(v[4], v[5], v[6], v[7]);
	}
}
/* (the row in registers, 8 values a lane at a time: rows of up to IT 256 values, each a multiple of 8 and every row 16-byte aligned. The
 * one-element kernel above read 2 bytes a lane: 1.88 ms for the looks layer's [12, 8192, 832], torch.compile's kernel 1.15) */
template <int IT> __global__ void __launch_bounds__(256) vis_softmax_v(SmArgs a)
{
	const int lane = threadIdx.x & 31;
	const int64_t r0 = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
	if (r0 >= a.R) return;
	const int64_t r = sm_row(r0, a);
	const int64_t i1 = r % a.ne1, i2 = (r / a.ne1) % a.ne2, i3 = r / (a.ne1 * a.ne2), xo = r * a.C, mo = i1 * a.ms1 + i2 * a.ms2 + i3 * a.ms3;
	const float s = a.s ? *a.s : 1.0f;
	float v[IT][8], mx = -INFINITY;
#pragma unroll
	for (int it = 0; it < IT; it++) {
		const int64_t c = ((int64_t)it * 32 + lane) * 8;
		if (c < a.C) {
			sm_ld8(a.x, a.io16 & 2, xo + c, v[it]);
			float m[8];
			if (a.m) sm_ld8(a.m, a.m16, mo + c, m);
#pragma unroll
			for (int j = 0; j < 8; j++) { v[it][j] = v[it][j] * s + (a.m ? m[j] : 0.0f); mx = fmaxf(mx, v[it][j]); }
		}
	}
	for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
	float sm = 0.0f;
#pragma unroll
	for (int it = 0; it < IT; it++)
		if (((int64_t)it * 32 + lane) * 8 < a.C)
#pragma unroll
			for (int j = 0; j < 8; j++) { v[it][j] = sm_e(v[it][j], mx); sm += v[it][j]; }
	for (int o = 16; o; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
	const float inv = mx == -INFINITY ? NAN : 1.0f / sm;   /* (a row of -inf: NaN, as PyTorch's) */
	if (a.st && lane == 0) { a.st[2 * r] = mx; a.st[2 * r + 1] = inv; }
#pragma unroll
	for (int it = 0; it < IT; it++) {
		const int64_t c = ((int64_t)it * 32 + lane) * 8;
		if (c < a.C) {
#pragma unroll
			for (int j = 0; j < 8; j++) v[it][j] *= inv;
			if (!a.only) sm_st8(a.y, a.io16 & 4, xo + c, v[it]);
			if (a.y16) sm_st8(a.y16, true, xo + c, v[it]);
		}
	}
}
template <int IT> __global__ void __launch_bounds__(256) vis_softmax_grad_v(const void *y, const void *dy, void *dx, int64_t R, int64_t C, int io16, SmArgs a)
{
	const int lane = threadIdx.x & 31;
	const int64_t r0 = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
	if (r0 >= R) return;
	const int64_t r = sm_row(r0, a);
	const int64_t o = r * C;
	const int64_t i1 = r % a.ne1, i2 = (r / a.ne1) % a.ne2, i3 = r / (a.ne1 * a.ne2), mo = i1 * a.ms1 + i2 * a.ms2 + i3 * a.ms3;
	const float s = a.s ? *a.s : 1.0f, mx = a.st ? a.st[2 * r] : 0.0f, inv = a.st ? a.st[2 * r + 1] : 0.0f;
	float yv[IT][8], gv[IT][8], d = 0.0f;
#pragma unroll
	for (int it = 0; it < IT; it++) {
		const int64_t c = ((int64_t)it * 32 + lane) * 8;
		if (c < C) {
			if (a.st) {   /* (y as the forward made it: x s + m, exp of that less the max, times 1 / sum) */
				sm_ld8(a.x, io16 & 1, o + c, yv[it]);
				float m[8];
				if (a.m) sm_ld8(a.m, a.m16, mo + c, m);
#pragma unroll
				for (int j = 0; j < 8; j++) yv[it][j] = sm_e(yv[it][j] * s + (a.m ? m[j] : 0.0f), mx) * inv;
			} else sm_ld8(y, io16 & 1, o + c, yv[it]);
			sm_ld8(dy, io16 & 2, o + c, gv[it]);
#pragma unroll
			for (int j = 0; j < 8; j++) d += yv[it][j] * gv[it][j];
		}
	}
	for (int k = 16; k; k >>= 1) d += __shfl_xor_sync(0xffffffffu, d, k);
	const float os = a.os ? *a.os : 1.0f;   /* (a following scale in the epilogue: epilogue_scale()) */
#pragma unroll
	for (int it = 0; it < IT; it++) {
		const int64_t c = ((int64_t)it * 32 + lane) * 8;
		if (c < C) {
#pragma unroll
			for (int j = 0; j < 8; j++) { const float w = yv[it][j] * (gv[it][j] - d); gv[it][j] = (a.os16 ? __bfloat162float(__float2bfloat16(w)) : w) * os; }
			sm_st8(dx, io16 & 4, o + c, gv[it]);
		}
	}
}
/* (compiler 4) softmax's gradient from its result: dx = y (dy - sum(y dy)) along rows of C; y, dy Float32 or BFloat16 (io16 1, 2), dx too (4),
 * the sum Float32; dx times a following scale (a.os) where one is in its epilogue. One warp a row. ggml's SOFT_MAX_BACK reads Float32: the autocast step widened both and rounded the result */
__global__ void __launch_bounds__(256) vis_softmax_grad(const void *y, const void *dy, void *dx, int64_t R, int64_t C, int io16, SmArgs a)
{
	const int lane = threadIdx.x & 31;
	const int64_t r0 = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
	if (r0 >= R) return;
	const int64_t r = sm_row(r0, a);
	const int64_t o = r * C;
	/* (a.st: y recomputed from x, the mask, the scale and the row's max and 1 / sum, as the forward made it) */
	const int64_t i1 = r % a.ne1, i2 = (r / a.ne1) % a.ne2, i3 = r / (a.ne1 * a.ne2), mo = i1 * a.ms1 + i2 * a.ms2 + i3 * a.ms3;
	const float s = a.s ? *a.s : 1.0f, mx = a.st ? a.st[2 * r] : 0.0f, inv = a.st ? a.st[2 * r + 1] : 0.0f;
	auto yat = [&](int64_t c) {
		if (!a.st) return epi_at(y, io16 & 1, o + c);
		float v = epi_at(a.x, io16 & 1, o + c) * s; if (a.m) v += epi_at(a.m, a.m16, mo + c);
		return sm_e(v, mx) * inv;
	};
	float d = 0.0f;
	for (int64_t c = lane; c < C; c += 32) d += yat(c) * epi_at(dy, io16 & 2, o + c);
	for (int k = 16; k; k >>= 1) d += __shfl_xor_sync(0xffffffffu, d, k);
	const float os = a.os ? *a.os : 1.0f;
	for (int64_t c = lane; c < C; c += 32) {
		float v = yat(c) * (epi_at(dy, io16 & 2, o + c) - d);
		v = (a.os16 ? __bfloat162float(__float2bfloat16(v)) : v) * os;
		if (io16 & 4) ((nv_bfloat16 *)dx)[o + c] = __float2bfloat16(v); else ((float *)dx)[o + c] = v;
	}
}


/* (compiler 4) a view whose rows are contiguous (a permute of a model's heads, [D, heads, rows] of [D, rows, heads]) made contiguous, 16 bytes a
 * load where the rows and strides allow, one element otherwise. ggml's copy moved an element a thread: 84 copies of the chess model's step,
 * 5.2 ms */
__global__ void __launch_bounds__(256) vis_view_copy(const char *s, char *d, int64_t ne0, int64_t ne1, int64_t ne2, int64_t s1, int64_t s2, int64_t s3, int64_t off, int es, int ch, int64_t n)
{
	const int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (t >= n) return;
	const int64_t c0 = ne0 / ch;
	int64_t r = t / c0;
	const int64_t i0 = (t % c0) * ch, i1 = r % ne1; r /= ne1;
	const int64_t i2 = r % ne2, i3 = r / ne2;
	const int64_t se = off + i0 + i1 * s1 + i2 * s2 + i3 * s3;
	const int bytes = ch * es;
	const char *sp = s + se * es;
	char *dp = d + t * (int64_t)bytes;
	if (bytes % 16 == 0) { for (int b = 0; b < bytes; b += 16) *(uint4 *)(dp + b) = *(const uint4 *)(sp + b); }
	else if (es == 4) *(uint32_t *)dp = *(const uint32_t *)sp;
	else *(uint16_t *)dp = *(const uint16_t *)sp;
}
/* y [N][C][H s][W s]: each value of x [N][C][H][W] repeated s times along H and W */
/* (compiler 4) the sum of the rows of x [n][c]: a block of 32 columns x 8 parts of the rows; a warp reads 32 adjacent columns of a row (one 128-byte
 * line), each part its rows in order, the 8 parts added in order (deterministic). A sum over a value's leading axes, a bias's gradient: it took a
 * transposing copy of the whole value first, then ggml's sum of rows (51 copies a training step of a 12-layer encoder, 12.4 of its 108 ms) */
/* (compiler 4) Float32 to BFloat16, rounded to nearest even (as ggml-cuda's copy), four values a thread where x is 16-byte aligned: an autocast
 * product's operand. ggml's element copy (cpy_scalar_contiguous) ran at about a third of the memory's bandwidth: 7.4 ms of the chess step's 34 */
/* BFloat16 to Float32 (exact), four values a thread where x is 8-byte aligned and y 16-byte: a saved activation's copy widened for its reader */
/* (compiler 4) VIS_ADAMW: ggml-cuda's opt_step_adamw_f32 (the same operations in the same order) of the gradient g s, the result p's update (in
 * place: y is p, each element read before it is written) */
__global__ void __launch_bounds__(256) vis_adamw(const float *p, const float *g, float *m, float *v, const float *pr, float *y, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	const float alpha = pr[0], beta1 = pr[1], beta2 = pr[2], eps = pr[3], wd = pr[4], beta1h = pr[5], beta2h = pr[6];
	const float gi = g[i] * pr[7];
	const float gmi = m[i] * beta1 + gi * (1.0f - beta1);
	const float gvi = v[i] * beta2 + gi * gi * (1.0f - beta2);
	m[i] = gmi;
	v[i] = gvi;
	const float mh = gmi * beta1h;
	const float vh = sqrtf(gvi * beta2h) + eps;
	y[i] = p[i] * (1.0f - alpha * wd) - alpha * mh / vh;
}
/* (compiler 4) the updates of up to MT_MAX tensors in one launch (VisOp::group), each element's as vis_adamw's: blocks of 1024 values of one
 * tensor (bfirst: each tensor's first block). The chess step's 153 updates were 153 launches of a few microseconds' work each; torch's fused
 * AdamW runs a step's in a few (multi_tensor_apply) */
constexpr int MT_MAX = 48;   /* (the tables go by value: a kernel's parameters are 4 KB) */
struct AdamwTab { const float *g[MT_MAX]; float *m[MT_MAX], *v[MT_MAX], *p[MT_MAX]; int64_t n[MT_MAX]; unsigned bfirst[MT_MAX + 1]; const float *pr; int count; };
__device__ int mt_member(const unsigned *bfirst, int count)   /* (the tensor of this block: the last whose first block is at most it) */
{
	int lo = 0, hi = count - 1;
	while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (bfirst[mid] <= blockIdx.x) lo = mid; else hi = mid - 1; }
	return lo;
}
/* (compiler 4) up to MT_MAX conversions to BFloat16 in one launch (group_casts()), each element's as vis_to_bf16's: blocks of 1024 values of one
 * tensor. The chess step's weights for its products were 74 launches of a few microseconds' work each */
struct CastTab { const float *x[MT_MAX]; nv_bfloat16 *y[MT_MAX]; int64_t n[MT_MAX]; unsigned bfirst[MT_MAX + 1]; int count; };
__global__ void __launch_bounds__(256) vis_to_bf16_multi(const CastTab a)
{
	const int k = mt_member(a.bfirst, a.count);
	const float *x = a.x[k];
	nv_bfloat16 *y = a.y[k];
	const int64_t n = a.n[k], i = (int64_t)(blockIdx.x - a.bfirst[k]) * 1024 + threadIdx.x * 4;
	if ((uintptr_t)x % 16 == 0 && (uintptr_t)y % 8 == 0 && i + 3 < n) {
		const float4 v = *(const float4 *)(x + i);
		nv_bfloat162 p[2] = { __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w) };
		*(uint2 *)(y + i) = *(const uint2 *)p;
	} else for (int64_t e = i; e < n && e < i + 4; e++) y[e] = __float2bfloat16(x[e]);
}
__global__ void __launch_bounds__(256) vis_adamw_multi(const AdamwTab a)
{
	const int k = mt_member(a.bfirst, a.count);
	const float *pr = a.pr, *g = a.g[k];
	float *m = a.m[k], *v = a.v[k], *p = a.p[k];
	const float alpha = pr[0], beta1 = pr[1], beta2 = pr[2], eps = pr[3], wd = pr[4], beta1h = pr[5], beta2h = pr[6], s = pr[7];
	const int64_t base = (int64_t)(blockIdx.x - a.bfirst[k]) * 1024;
#pragma unroll
	for (int e = 0; e < 4; e++) {
		const int64_t i = base + e * 256 + threadIdx.x;
		if (i >= a.n[k]) return;
		const float gi = g[i] * s;
		const float gmi = m[i] * beta1 + gi * (1.0f - beta1);
		const float gvi = v[i] * beta2 + gi * gi * (1.0f - beta2);
		m[i] = gmi;
		v[i] = gvi;
		const float mh = gmi * beta1h;
		const float vh = sqrtf(gvi * beta2h) + eps;
		p[i] = p[i] * (1.0f - alpha * wd) - alpha * mh / vh;
	}
}
/* (compiler 4) VIS_SUMSQ of up to MT_MAX gradients a launch, each summed in the order of the per-tensor path it replaces (Tr::sumsq()): the
 * product x x (Float32, rounded as the product's node wrote it: __fmul_rn, no fused multiply-add), then where n has columns C, vis_colsum_v's
 * order (pass A), vis_colsum_finish's (pass B) and ggml's sum of one row of C (pass C, reduce_row_f32: ggml-cuda's sum_rows of one row, 512
 * threads); else that sum of one row of all n. The sums are bit for bit the per-tensor path's */
struct SqTab { const void *x[MT_MAX]; int64_t n[MT_MAX], c[MT_MAX], P[MT_MAX], slot[MT_MAX], csum[MT_MAX], part[MT_MAX]; int dt[MT_MAX]; unsigned bfirst[MT_MAX + 1]; float *T; int count; };
__device__ __forceinline__ float mt_sq(const void *x, int dt, int64_t i)
{
	const float v = dt == 1 ? __bfloat162float(((const nv_bfloat16 *)x)[i]) : dt == 2 ? __half2float(((const __half *)x)[i]) : ((const float *)x)[i];
	return __fmul_rn(v, v);
}
__global__ void __launch_bounds__(256) mt_sumsq_cols(const SqTab a)   /* (pass A: blocks of (column block, part) per gradient with columns) */
{
	constexpr int V = 4;
	__shared__ float acc8[8][32 * V + 1];
	const int k = mt_member(a.bfirst, a.count);
	const void *x = a.x[k];
	const int dt = a.dt[k];
	const int64_t c = a.c[k], n = a.n[k] / c, P = a.P[k], cb = (c + 32 * V - 1) / (32 * V), b = blockIdx.x - a.bfirst[k];
	float *part = a.T + (P == 1 ? a.csum[k] : a.part[k]);
	const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
	const int64_t col = (b % cb) * 32 * V + (int64_t)lane * V, p = b / cb;
	const int64_t rows = (n + P - 1) / P, lo = p * rows, hi = lo + rows < n ? lo + rows : n;
	float acc[4][V];
#pragma unroll
	for (int q = 0; q < 4; q++)
#pragma unroll
		for (int j = 0; j < V; j++) acc[q][j] = 0.0f;
	if (col < c) {
		const int64_t per = (hi - lo + 7) / 8, r0 = lo + g * per, r1 = r0 + per < hi ? r0 + per : hi;
		int64_t r = r0;
		for (; r + 4 <= r1; r += 4) {
			float v[4][V];
#pragma unroll
			for (int q = 0; q < 4; q++)
#pragma unroll
				for (int j = 0; j < V; j++) v[q][j] = mt_sq(x, dt, (r + q) * c + col + j);
#pragma unroll
			for (int q = 0; q < 4; q++)
#pragma unroll
				for (int j = 0; j < V; j++) acc[q][j] += v[q][j];
		}
		for (; r < r1; r++) for (int j = 0; j < V; j++) acc[0][j] += mt_sq(x, dt, r * c + col + j);
	}
#pragma unroll
	for (int j = 0; j < V; j++) acc8[g][lane * V + j] = (acc[0][j] + acc[1][j]) + (acc[2][j] + acc[3][j]);
	__syncthreads();
	for (int q8 = threadIdx.x; q8 < 32 * V; q8 += blockDim.x) {
		const int64_t cc = (b % cb) * 32 * V + q8;
		if (cc >= c) continue;
		float w[8];
		for (int q = 0; q < 8; q++) w[q] = acc8[q][q8];
		(P == 1 ? part : part + p * c)[cc] = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
	}
}
__global__ void mt_sumsq_finish(const SqTab a)   /* (pass B: vis_colsum_finish's, blocks of 256 columns per gradient of several parts) */
{
	const int k = mt_member(a.bfirst, a.count);
	const int64_t c = a.c[k], P = a.P[k], col = (int64_t)(blockIdx.x - a.bfirst[k]) * blockDim.x + threadIdx.x;
	if (col >= c) return;
	const float *part = a.T + a.part[k];
	float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
	int64_t p = 0;
	for (; p + 4 <= P; p += 4) { a0 += part[p * c + col]; a1 += part[(p + 1) * c + col]; a2 += part[(p + 2) * c + col]; a3 += part[(p + 3) * c + col]; }
	for (; p < P; p++) a0 += part[p * c + col];
	a.T[a.csum[k] + col] = (a0 + a1) + (a2 + a3);
}
/* (pass C: a block of 512 threads per gradient, the loop of ggml-cuda's reduce_row_f32 (reduce_rows.cuh, MIT: ggml authors) and its
 * block_reduce, over the columns' sums or over all n squares) */
__global__ void __launch_bounds__(512) mt_sumsq_rows(const SqTab a)
{
	const int k = blockIdx.x;
	const bool cols = a.c[k] > 0;
	const int ncols = (int)(cols ? a.c[k] : a.n[k]);
	const float *cs = a.T + a.csum[k];
	const int col = threadIdx.x;
	float sum = 0.0f;
	constexpr int num_unroll = 8;
	float temp[num_unroll];
	float sum_temp[num_unroll] = { 0.0f };
	for (int i = col; i < ncols;) {
		for (int j = 0; j < num_unroll; ++j) {
			temp[j] = i < ncols ? (cols ? cs[i] : mt_sq(a.x[k], a.dt[k], i)) : 0.0f;
			i += blockDim.x;
		}
		for (int j = 0; j < num_unroll; ++j) sum_temp[j] += temp[j];
	}
	for (int j = 0; j < num_unroll; ++j) sum += sum_temp[j];
	__shared__ float shared_vals[32];
	sum = block_reduce<block_reduce_method::SUM>(sum, shared_vals);
	if (col == 0) a.T[a.slot[k]] = sum;
}
__global__ void mt_sumsq_total(float *T, int count)   /* (the sums added in their order, as the chain of additions did) */
{
	float s = T[0];
	for (int k = 1; k < count; k++) s = s + T[k];
	T[count] = s;
}
/* (compiler 4) VIS_WIDEN: an input of narrow integers (or Bool) uploaded as its bytes, widened here to the dtype ggml holds it as: Int32 (Bool:
 * Float32 0 and 1). Widened on the host it was 4 times the bytes over the bus, and the host's conversion (the chess step's board bytes: 2.0 ms a step
 * at 64 rows) */
__global__ void __launch_bounds__(256) vis_widen(const void *x, void *y, int64_t n, int kind)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= n) return;
	switch (kind) {
	case VIS_SRC_U8: ((int32_t *)y)[i] = ((const uint8_t *)x)[i]; break;
	case VIS_SRC_I8: ((int32_t *)y)[i] = ((const int8_t *)x)[i]; break;
	case VIS_SRC_U16: ((int32_t *)y)[i] = ((const uint16_t *)x)[i]; break;
	case VIS_SRC_I16: ((int32_t *)y)[i] = ((const int16_t *)x)[i]; break;
	default: ((float *)y)[i] = ((const uint8_t *)x)[i] ? 1.0f : 0.0f; break;
	}
}
}   // namespace
extern "C" bool skein_vision_widen_set(void *dst, const void *host, int64_t n, int kind)
{
	cudaPointerAttributes a;
	if (cudaPointerGetAttributes(&a, dst) != cudaSuccess || a.type != cudaMemoryTypeDevice) { (void)cudaGetLastError(); return false; }
	const size_t bytes = (size_t)n * (kind == VIS_SRC_U16 || kind == VIS_SRC_I16 ? 2 : 1);
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;   /* (per device: the bytes' place, kept at the largest seen) */
	std::lock_guard<std::mutex> lk(mu);
	int prev = 0;
	cudaGetDevice(&prev);
	cudaSetDevice(a.device);
	std::pair<void *, size_t> &st = stage[a.device];
	bool ok = true;
	if (st.second < bytes) {
		if (st.first) cudaFree(st.first);
		st = { nullptr, 0 };
		ok = cudaMalloc(&st.first, bytes) == cudaSuccess;
		if (ok) st.second = bytes; else { st.first = nullptr; (void)cudaGetLastError(); }
	}
	if (ok && n > 0) {
		ok = cudaMemcpyAsync(st.first, host, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread) == cudaSuccess;
		if (ok) vis_widen<<<blocks(n), 256, 0, cudaStreamPerThread>>>(st.first, dst, n, kind);
		ok = ok && cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess;
		if (!ok) (void)cudaGetLastError();
	}
	cudaSetDevice(prev);
	return ok;
}
namespace {
__global__ void __launch_bounds__(256) vis_to_f32(const nv_bfloat16 *x, float *y, int64_t n, int vec)
{
	const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * (vec ? 4 : 1);
	if (i >= n) return;
	if (vec && i + 4 <= n) {
		const nv_bfloat162 *p = (const nv_bfloat162 *)(x + i);
		const float2 a = __bfloat1622float2(p[0]), b = __bfloat1622float2(p[1]);
		*(float4 *)(y + i) = make_float4(a.x, a.y, b.x, b.y);
	} else for (int64_t k = i; k < n && k < i + (vec ? 4 : 1); k++) y[k] = __bfloat162float(x[k]);
}
__global__ void __launch_bounds__(256) vis_to_bf16(const float *x, nv_bfloat16 *y, int64_t n, int vec)
{
	const int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * (vec ? 4 : 1);
	if (vec && i + 3 < n) {
		const float4 v = *(const float4 *)(x + i);
		nv_bfloat162 p[2] = { __floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w) };
		*(uint2 *)(y + i) = *(const uint2 *)p;
	} else for (int64_t k = i; k < n && k < i + (vec ? 4 : 1); k++) y[k] = __float2bfloat16(x[k]);
}

/* (compiler 4) the column sums of x [n][c] (Float32, or BFloat16 as it is: BF) in Float32, as torch's: a block per 64 columns (a lane two
 * adjacent ones, read together) and part of the rows (colsum_parts(): enough blocks to fill the device, P parts), its 8 warps each a slice of the
 * part's rows, each lane four running sums (rows apart by 4) added pairwise, then the warps' sums as a tree; P > 1: each part's sums into
 * part[p][col], added in a second pass (four running sums again). The order depends on the shape only: the same bits on every device. Before,
 * Float64 sums (slow on GPUs without Float64 units) and a Float32 copy of every BFloat16 gradient first */
template <bool BF> __device__ __forceinline__ float2 cs_ld2(const void *x, int64_t at, bool two)
{
	if (BF) {
		const nv_bfloat16 *b = (const nv_bfloat16 *)x + at;
		if (two) return __bfloat1622float2(*(const nv_bfloat162 *)b);
		return make_float2(__bfloat162float(b[0]), 0.0f);
	}
	const float *f = (const float *)x + at;
	if (two) return *(const float2 *)f;
	return make_float2(f[0], 0.0f);
}
template <bool BF> __global__ void __launch_bounds__(256) vis_colsum(const void *x, float *part, int64_t n, int64_t c, int64_t P, nv_bfloat16 *y16)
{
	__shared__ float2 acc8[8][33];
	const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
	const int64_t col = (int64_t)blockIdx.x * 64 + 2 * lane, p = blockIdx.y;
	const int64_t rows = (n + P - 1) / P, lo = p * rows, hi = lo + rows < n ? lo + rows : n;
	const bool pair = (c & 1) == 0;   /* (two adjacent columns read together: an even row length keeps them aligned) */
	float2 a[4] = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f } };
	if (col < c) {
		const bool two = col + 1 < c;
		const int64_t per = (hi - lo + 7) / 8, r0 = lo + g * per, r1 = r0 + per < hi ? r0 + per : hi;
		auto ld = [&](int64_t r) -> float2 {
			if (pair || !two) return cs_ld2<BF>(x, r * c + col, two);
			return make_float2(cs_ld2<BF>(x, r * c + col, false).x, cs_ld2<BF>(x, r * c + col + 1, false).x);
		};
		auto put16 = [&](int64_t r, float2 v) {   /* (the products' copy of x, as vis_to_bf16 rounds) */
			if (BF || !y16) return;
			y16[r * c + col] = __float2bfloat16(v.x);
			if (two) y16[r * c + col + 1] = __float2bfloat16(v.y);
		};
		int64_t r = r0;
		for (; r + 4 <= r1; r += 4) {
			const float2 v0 = ld(r), v1 = ld(r + 1), v2 = ld(r + 2), v3 = ld(r + 3);
			a[0].x += v0.x; a[0].y += v0.y; a[1].x += v1.x; a[1].y += v1.y; a[2].x += v2.x; a[2].y += v2.y; a[3].x += v3.x; a[3].y += v3.y;
			put16(r, v0); put16(r + 1, v1); put16(r + 2, v2); put16(r + 3, v3);
		}
		for (; r < r1; r++) { const float2 v = ld(r); a[0].x += v.x; a[0].y += v.y; put16(r, v); }
	}
	acc8[g][lane] = make_float2((a[0].x + a[1].x) + (a[2].x + a[3].x), (a[0].y + a[1].y) + (a[2].y + a[3].y));
	__syncthreads();
	if (g == 0 && col < c) {
		float2 w[8];
		for (int k = 0; k < 8; k++) w[k] = acc8[k][lane];
		const float sx = ((w[0].x + w[1].x) + (w[2].x + w[3].x)) + ((w[4].x + w[5].x) + (w[6].x + w[7].x));
		const float sy = ((w[0].y + w[1].y) + (w[2].y + w[3].y)) + ((w[4].y + w[5].y) + (w[6].y + w[7].y));
		float *o = P == 1 ? part : part + p * c;
		o[col] = sx;
		if (col + 1 < c) o[col + 1] = sy;
	}
}
/* (compiler 4) the column sum with 16 bytes a lane: 4 Float32 or 8 BFloat16 columns, four rows in flight. One lane's 4 or 8 bytes a row left the
 * loads too few to fill the memory system: the chess step's bias gradients, [16384, 2048] BFloat16 in 411 us (163 GB/s) and [16384, 512] Float32
 * with its BFloat16 copy in 124 us, on the 3090. Each column summed in the same order as vis_colsum (rows in 8 runs, 4 sums interleaved) */
/* V values from element e on, Float32 or BFloat16 (bf), 16-byte aligned at a multiple of V */
template <int V> __device__ __forceinline__ void ldv(const void *p, bool bf, int64_t e, float *v)
{
	if (bf) {
		const nv_bfloat162 *h = (const nv_bfloat162 *)((const nv_bfloat16 *)p + e);
#pragma unroll
		for (int j = 0; j < V / 2; j++) { const float2 f = __bfloat1622float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
	} else {
		const float4 *f = (const float4 *)((const float *)p + e);
#pragma unroll
		for (int j = 0; j < V / 4; j++) { const float4 q = f[j]; v[4 * j] = q.x; v[4 * j + 1] = q.y; v[4 * j + 2] = q.z; v[4 * j + 3] = q.w; }
	}
}
/* (GG) gelu_grad's pass before the sum (VisOp::gg_*): the operand x is gelu_grad's result, made here from dy and gx as vis_gelu_grad makes it
 * (dy gelu'(gx), rounded to x's dtype) and written to x, the sum reading the value written */
struct GeluPro { const void *dy, *gx; int io16; bool tanh_form; };
template <bool BF, bool GG = false> __global__ void __launch_bounds__(256) vis_colsum_v(const void *x, float *part, int64_t n, int64_t c, int64_t P, nv_bfloat16 *y16, GeluPro gp = {})
{
	constexpr int V = BF ? 8 : 4;
	__shared__ float acc8[8][32 * V + 1];
	const int lane = threadIdx.x & 31, g = threadIdx.x >> 5;
	const int64_t col = (int64_t)blockIdx.x * 32 * V + (int64_t)lane * V, p = blockIdx.y;
	const int64_t rows = (n + P - 1) / P, lo = p * rows, hi = lo + rows < n ? lo + rows : n;
	float a[4][V];
#pragma unroll
	for (int q = 0; q < 4; q++)
#pragma unroll
		for (int j = 0; j < V; j++) a[q][j] = 0.0f;
	auto ld = [&](int64_t r, float *v) {
		if (GG) {
			float d[V], gx[V];
			ldv<V>(gp.dy, gp.io16 & 1, r * c + col, d);
			ldv<V>(gp.gx, gp.io16 & 2, r * c + col, gx);
#pragma unroll
			for (int j = 0; j < V; j++) d[j] = d[j] * gelu_d(gx[j], gp.tanh_form);
			if (BF) {
				nv_bfloat162 h[V / 2];
#pragma unroll
				for (int j = 0; j < V / 2; j++) { h[j] = __floats2bfloat162_rn(d[2 * j], d[2 * j + 1]); const float2 f = __bfloat1622float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
				*(uint4 *)((nv_bfloat16 *)x + r * c + col) = *(const uint4 *)h;
			} else {
#pragma unroll
				for (int j = 0; j < V; j++) v[j] = d[j];
				*(float4 *)((float *)x + r * c + col) = make_float4(d[0], d[1], d[2], d[3]);
			}
			return;
		}
		const uint4 u = *(const uint4 *)((const char *)x + (size_t)(r * c + col) * (BF ? 2 : 4));
		if (BF) {
			const nv_bfloat162 *h = (const nv_bfloat162 *)&u;
#pragma unroll
			for (int j = 0; j < 4; j++) { const float2 f = __bfloat1622float2(h[j]); v[2 * j] = f.x; v[2 * j + 1] = f.y; }
		} else { v[0] = __uint_as_float(u.x); v[1] = __uint_as_float(u.y); v[2] = __uint_as_float(u.z); v[3] = __uint_as_float(u.w); }
	};
	auto put16 = [&](int64_t r, const float *v) {   /* (the products' copy of x, as vis_to_bf16 rounds) */
		if (BF || !y16) return;
		nv_bfloat162 h[2] = { __floats2bfloat162_rn(v[0], v[1]), __floats2bfloat162_rn(v[2], v[3]) };
		*(uint2 *)(y16 + r * c + col) = *(const uint2 *)h;
	};
	if (col < c) {
		const int64_t per = (hi - lo + 7) / 8, r0 = lo + g * per, r1 = r0 + per < hi ? r0 + per : hi;
		int64_t r = r0;
		for (; r + 4 <= r1; r += 4) {
			float v[4][V];
#pragma unroll
			for (int q = 0; q < 4; q++) ld(r + q, v[q]);
#pragma unroll
			for (int q = 0; q < 4; q++) {
#pragma unroll
				for (int j = 0; j < V; j++) a[q][j] += v[q][j];
				put16(r + q, v[q]);
			}
		}
		for (; r < r1; r++) { float v[V]; ld(r, v); for (int j = 0; j < V; j++) a[0][j] += v[j]; put16(r, v); }
	}
#pragma unroll
	for (int j = 0; j < V; j++) acc8[g][lane * V + j] = (a[0][j] + a[1][j]) + (a[2][j] + a[3][j]);
	__syncthreads();
	for (int k = threadIdx.x; k < 32 * V; k += blockDim.x) {
		const int64_t cc = (int64_t)blockIdx.x * 32 * V + k;
		if (cc >= c) continue;
		float w[8];
		for (int q = 0; q < 8; q++) w[q] = acc8[q][k];
		(P == 1 ? part : part + p * c)[cc] = ((w[0] + w[1]) + (w[2] + w[3])) + ((w[4] + w[5]) + (w[6] + w[7]));
	}
}
__global__ void vis_colsum_finish(const float *part, float *y, int64_t c, int64_t P)
{
	const int64_t col = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (col >= c) return;
	float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
	int64_t p = 0;
	for (; p + 4 <= P; p += 4) { a0 += part[p * c + col]; a1 += part[(p + 1) * c + col]; a2 += part[(p + 2) * c + col]; a3 += part[(p + 3) * c + col]; }
	for (; p < P; p++) a0 += part[p * c + col];
	y[col] = (a0 + a1) + (a2 + a3);
}

__global__ void vis_erf(const float *x, float *y, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = erff(x[i]);
}

__global__ void vis_upsample(const float *x, float *y, int64_t W, int s, int64_t n)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int64_t Wy = W * s, row = idx / Wy, col = idx % Wy;   /* (row: over N C H s) */
	y[idx] = x[(row / s) * W + col / s];
}


/* ---- attention of many queries (a UNet's or a DiT's self and cross attention), fused: softmax(q k^T scale) v without the scores in memory ----
 * A block takes 64 queries (128 from 256 queries on) of one head (a warp 16: the rows of an m16n8k16 product) against every key, 32 keys a tile. A tile's keys and
 * values are read once a block (Float32) and staged in shared memory as Float16: K by rows ([key][d]: a B operand's pair of d's is one
 * load), V transposed ([d][key]: a B operand's pair of keys is one load); rows are padded by 8 halves so that a warp's 32 loads fall in 32
 * banks. Per 16 keys a warp computes S = Q K^T (Float32 sums; Q held in registers as Float16, times scale log2(e)), keeps the softmax
 * online per query row (its largest score m and the sum l of 2^(s - m); when m grows the sum and the partial result are scaled by
 * 2^(m_old - m_new)), rounds the 16 weights to Float16, which in the layout of two score tiles is the A operand of O += P V, and adds
 * that product (Float32). At the end o / l. NV = D / 8 result tiles a thread; KS = ceil(D / 16) steps of 16 dimensions (D = 40: the
 * last 8 dimensions of Q and K zeros). */
__device__ __forceinline__ void vis_mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1)
{
	asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t vis_h2(float x, float y) { const half2 h = __floats2half2_rn(x, y); return *(const uint32_t *)&h; }
/* (compiler 4) the attention kernels' element: Float16 (with v's and dy's powers of two), or BFloat16 as FlashAttention's under autocast: BFloat16
 * operands, Float32 sums and softmax, the probabilities rounded to BFloat16 for their products, no scales (BFloat16 has Float32's range) */
template <bool BF> struct AtE { typedef half T; };
template <> struct AtE<true> { typedef nv_bfloat16 T; };
template <bool BF> __device__ __forceinline__ void at_mma(float *d, const uint32_t *a, uint32_t b0, uint32_t b1)
{
	if (BF) asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
	else vis_mma(d, a, b0, b1);
}
template <bool BF> __device__ __forceinline__ uint32_t at_h2(float x, float y)
{
	if (BF) { const nv_bfloat162 h = __floats2bfloat162_rn(x, y); return *(const uint32_t *)&h; }
	return vis_h2(x, y);
}
template <bool BF> __device__ __forceinline__ typename AtE<BF>::T at_1(float x);
template <> __device__ __forceinline__ half at_1<false>(float x) { return __float2half(x); }
template <> __device__ __forceinline__ nv_bfloat16 at_1<true>(float x) { return __float2bfloat16(x); }


/* c of a sample's key head from pass 0's pieces (every warp of a block alike). 0, Inf or NaN: 1, and Inf or NaN reach the results as in the decomposition */
__device__ __forceinline__ float vag_c(const float *part)
{
	const int lane = threadIdx.x % 32;
	float m = fmaxf(part[lane], part[lane + 32]);
	for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	return m > 0.0f && m < INFINITY ? exp2f(-fminf(fmaxf(ceilf(log2f(m)), -126.0f), 126.0f)) : 1.0f;
}

/* (compiler 4) the largest magnitude of x [B][H][R][D] (strides sb, sh, sr: any view whose rows are contiguous), per sample and head, in AG_SPLIT pieces
 * (part[(b H + h) AG_SPLIT + piece]): v's scale for the attention kernels (vag_c), one read of v */
__global__ void vis_absmax(const float *x, int64_t sb, int64_t sh, int64_t sr, int H, int R, int D, float *part)
{
	const int bh = blockIdx.x / AG_SPLIT, b = bh / H, h = bh % H;
	const int64_t n = (int64_t)R * D, per = (n + AG_SPLIT - 1) / AG_SPLIT, from = (int64_t)(blockIdx.x % AG_SPLIT) * per, to = min(n, from + per);
	const float *base = x + (int64_t)b * sb + (int64_t)h * sh;
	float m = 0.0f;
	for (int64_t i = from + threadIdx.x; i < to; i += blockDim.x) m = fmaxf(m, fabsf(base[i / D * sr + i % D]));
	for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	__shared__ float w[32];
	if (threadIdx.x % 32 == 0) w[threadIdx.x / 32] = m;
	__syncthreads();
	if (threadIdx.x == 0) {
		for (int i = 1; i < (int)blockDim.x / 32; i++) m = fmaxf(m, w[i]);
		part[blockIdx.x] = m;
	}
}

/* (each of q, k, v and the result as [B][H][rows][D], or as [B][rows][H][D], the layout before a model's permute: the element strides of a head and of a row) */
struct AttnArgs { const void *q, *k, *v; void *out; int H, Hk, T, S; float scale_log2; int qsh, qsr, ksh, ksr, vsh, vsr, osh, osr; int64_t qsb, ksb, vsb; int causal; const float *vc;
	int in16, out16; float *lse; };   /* (lse: attn_lse's rows, else nullptr) (compiler 4: batch strides, causal, v's scale; autocast: q, k, v in BFloat16 (in16), the result written in BFloat16 (out16)) */
/* (compiler 4, autocast) two adjacent values of an operand, element i, Float32 or BFloat16 (h) */
__device__ __forceinline__ float2 at_ld2(const void *p, int64_t i, int h)
{
	if (h) return __bfloat1622float2(*(const nv_bfloat162 *)((const nv_bfloat16 *)p + i));
	return *(const float2 *)((const float *)p + i);
}

constexpr int AT_KT = 32;   /* (the warps of a block, 16 queries each: 8 from 256 queries on, a tile of keys staged once per 128 queries; else 4) */

template <int NV, int AT_WARPS, bool BF> __global__ void __launch_bounds__(AT_WARPS * 32) vis_attention(const AttnArgs a)
{
	constexpr int D = 8 * NV, KS = (NV + 1) / 2, KR = 16 * KS + 8, VR = AT_KT + 8;
	const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
	const int qblocks = (a.T + 16 * AT_WARPS - 1) / (16 * AT_WARPS);
	const int qb = blockIdx.x % qblocks, bh = blockIdx.x / qblocks, h = bh % a.H, b = bh / a.H, hk = h / (a.H / a.Hk);
	const int64_t q = (int64_t)b * a.qsb + (int64_t)h * a.qsh;   /* (element offsets: the operands' dtype is a.in16's) */
	const int64_t k = (int64_t)b * a.ksb + (int64_t)hk * a.ksh, v = (int64_t)b * a.vsb + (int64_t)hk * a.vsh;
	const int ksr = a.ksr, vsr = a.vsr;   /* (32-bit row strides: a head's rows are within 2^31 values, checked by the host) */
	__shared__ __align__(16) typename AtE<BF>::T sk[AT_KT * KR];
	__shared__ __align__(16) typename AtE<BF>::T sv[D * VR];
	const int r0 = (qb * AT_WARPS + warp) * 16 + g, r1 = r0 + 8;   /* this thread's two query rows */
	/* Q: the A operands of its rows, d = 16 ks + 2 t (+ 1), and + 8 */
	uint32_t qa[KS][4];
#pragma unroll
	for (int ks = 0; ks < KS; ks++) {
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int row = e & 1 ? r1 : r0, d = 16 * ks + 2 * t + (e & 2 ? 8 : 0);
			float x0 = 0.0f, x1 = 0.0f;
			if (row < a.T && d < D) { const float2 f = at_ld2(a.q, q + row * a.qsr + d, a.in16); const float sq = BF ? 1.0f : a.scale_log2; x0 = f.x * sq; x1 = f.y * sq; }   /* (BF: as flash, q rounded as it is, the scores scaled in Float32) */
			qa[ks][e] = at_h2<BF>(x0, x1);
		}
	}
	float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
	float o[NV][4];
#pragma unroll
	for (int n = 0; n < NV; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
	/* (compiler 4) causal: query i sees the keys j <= i + S - T (S >= T); the block stops after the keys its last row sees, a warp after its own */
	const int off = a.S - a.T, kend = a.causal ? min(a.S, min(a.T, (qb + 1) * 16 * AT_WARPS) + off) : a.S;
	const int wend = a.causal ? min(a.T, (qb * AT_WARPS + warp) * 16 + 16) + off : a.S;
	const int lim0 = a.causal ? min(a.S, r0 + off + 1) : a.S, lim1 = a.causal ? min(a.S, r1 + off + 1) : a.S;
	/* (compiler 4) v staged times cv, a power of two that puts its largest magnitude in Float16's range (vag_c of the pieces of vis_absmax), the result
	 * divided by it: exact, where a scaled copy of v was two passes and a third to scale the result back */
	const float cv = !BF && a.vc ? vag_c(a.vc + (int64_t)(b * a.Hk + hk) * AG_SPLIT) : 1.0f;
	for (int kt = 0; kt < kend; kt += AT_KT) {
		__syncthreads();   /* (every warp is done with the tile before) */
		for (int i = threadIdx.x; i < AT_KT * D / 2; i += AT_WARPS * 32) {   /* two values a load; keys past S: zeros */
			const int key = i / (D / 2), d = (i % (D / 2)) * 2;
			float2 kv = make_float2(0.0f, 0.0f), vv = make_float2(0.0f, 0.0f);
			if (kt + key < a.S) { kv = at_ld2(a.k, k + (int64_t)(kt + key) * ksr + d, a.in16); vv = at_ld2(a.v, v + (int64_t)(kt + key) * vsr + d, a.in16); }
			*(uint32_t *)&sk[key * KR + d] = at_h2<BF>(kv.x, kv.y);
			sv[d * VR + key] = at_1<BF>(vv.x * cv); sv[(d + 1) * VR + key] = at_1<BF>(vv.y * cv);
		}
		if (16 * KS > D) for (int i = threadIdx.x; i < AT_KT * (16 * KS - D); i += AT_WARPS * 32) sk[(i / (16 * KS - D)) * KR + D + i % (16 * KS - D)] = at_1<BF>(0.0f);
		__syncthreads();
#pragma unroll
		for (int j = 0; j < AT_KT; j += 16) {
			if (kt + j >= a.S || kt + j >= wend) break;
			float sa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };   /* keys kt + j + 0 .. 7 and + 8 .. 15 */
#pragma unroll
			for (int ks = 0; ks < KS; ks++) {
				const uint32_t *ka = (const uint32_t *)&sk[(j + g) * KR + 16 * ks + 2 * t], *kb = (const uint32_t *)&sk[(j + 8 + g) * KR + 16 * ks + 2 * t];
				at_mma<BF>(sa, qa[ks], ka[0], ka[4]);
				at_mma<BF>(sb, qa[ks], kb[0], kb[4]);
			}
			/* row r0: sa[0..1], sb[0..1]; row r1: sa[2..3], sb[2..3]; the columns: keys kt + j + 2 t (+ 1), and + 8 */
			float x[8] = { sa[0], sa[1], sb[0], sb[1], sa[2], sa[3], sb[2], sb[3] };
			if (BF) for (int i = 0; i < 8; i++) x[i] *= a.scale_log2;
			const int c0 = kt + j + 2 * t;
			if (c0 + 9 >= min(lim0, lim1)) {
				const int keys[4] = { c0, c0 + 1, c0 + 8, c0 + 9 };
#pragma unroll
				for (int i = 0; i < 4; i++) { if (keys[i] >= lim0) x[i] = -INFINITY; if (keys[i] >= lim1) x[4 + i] = -INFINITY; }
			}
			float t0 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), t1 = fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]));
			t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
			t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
			const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1);
			const float f0 = exp2f(m0 - n0), f1 = exp2f(m1 - n1);   /* (the first tile: 2^-inf = 0 of nothing yet; a NaN or +inf score: NaN, as the decomposition's) */
#pragma unroll
			for (int i = 0; i < 4; i++) { x[i] = exp2f(x[i] - n0); x[4 + i] = exp2f(x[4 + i] - n1); }
			l0 = l0 * f0 + (x[0] + x[1] + x[2] + x[3]); l1 = l1 * f1 + (x[4] + x[5] + x[6] + x[7]);
			m0 = n0; m1 = n1;
			const uint32_t pa[4] = { at_h2<BF>(x[0], x[1]), at_h2<BF>(x[4], x[5]), at_h2<BF>(x[2], x[3]), at_h2<BF>(x[6], x[7]) };
#pragma unroll
			for (int n = 0; n < NV; n++) {
				const uint32_t *vb = (const uint32_t *)&sv[(8 * n + g) * VR + j + 2 * t];
				o[n][0] *= f0; o[n][1] *= f0; o[n][2] *= f1; o[n][3] *= f1;
				at_mma<BF>(o[n], pa, vb[0], vb[4]);
			}
		}
	}
	l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
	l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
	if (a.lse && t == 0) {   /* (BF only: cv is 1) */
		const int64_t lo = ((int64_t)b * a.H + h) * a.T;
		if (r0 < a.T) a.lse[lo + r0] = m0 + log2f(l0);
		if (r1 < a.T) a.lse[lo + r1] = m1 + log2f(l1);
	}
	l0 *= cv; l1 *= cv;
	const int64_t ob = (int64_t)b * a.H * a.T * D + (int64_t)h * a.osh;
#pragma unroll
	for (int n = 0; n < NV; n++) {
		const int64_t i0 = ob + (int64_t)r0 * a.osr + 8 * n + 2 * t, i1 = ob + (int64_t)r1 * a.osr + 8 * n + 2 * t;
		if (a.out16) {
			if (r0 < a.T) *(nv_bfloat162 *)((nv_bfloat16 *)a.out + i0) = __floats2bfloat162_rn(o[n][0] / l0, o[n][1] / l0);
			if (r1 < a.T) *(nv_bfloat162 *)((nv_bfloat16 *)a.out + i1) = __floats2bfloat162_rn(o[n][2] / l1, o[n][3] / l1);
		} else {
			if (r0 < a.T) *(float2 *)((float *)a.out + i0) = make_float2(o[n][0] / l0, o[n][1] / l0);
			if (r1 < a.T) *(float2 *)((float *)a.out + i1) = make_float2(o[n][2] / l1, o[n][3] / l1);
		}
	}
}

template <int NV> void attention_launch(const AttnArgs &a, int64_t B, cudaStream_t st, bool bf)
{
	const int W = 4;   /* (8 warps a block, a tile staged once per 128 queries, measured slower: 1.82 against 1.68 ms for 2 x 10 heads of 4096 x 4096) */
	const int64_t qblocks = (a.T + 16 * W - 1) / (16 * W);
	if (bf) vis_attention<NV, 4, true><<<(unsigned)(B * a.H * qblocks), 128, 0, st>>>(a);
	else if (W == 8) vis_attention<NV, 8, false><<<(unsigned)(B * a.H * qblocks), 256, 0, st>>>(a);
	else vis_attention<NV, 4, false><<<(unsigned)(B * a.H * qblocks), 128, 0, st>>>(a);
}

int attention(ggml_backend_cuda_context *ctx, const VisOp &o, const float *q, const float *k, const float *v, float *out, float *lse)
{
	const int64_t D = o.D;
	AttnArgs a = { q, k, v, out, (int)o.Hq, (int)o.Hk, (int)o.T, (int)o.Sk, o.attn_scale * 1.4426950408889634f,
		(int)(o.q_rows_first ? D : o.T * D), (int)(o.q_rows_first ? o.Hq * D : D), (int)(o.k_rows_first ? D : o.Sk * D), (int)(o.k_rows_first ? o.Hk * D : D),
		(int)(o.v_rows_first ? D : o.Sk * D), (int)(o.v_rows_first ? o.Hk * D : D), (int)(o.out_rows_first ? D : o.T * D), (int)(o.out_rows_first ? o.Hq * D : D),
		o.Hq * o.T * D, o.Hk * o.Sk * D, o.Hk * o.Sk * D };
	if (o.Hq * o.T * D > INT32_MAX || o.Hk * o.Sk * D > INT32_MAX) return 1;
	/* (compiler 4) an operand as any view (VisOp::lay: q, k, v): its strides */
	if (o.lay[0][0]) { if (o.lay[0][1] > INT32_MAX || o.lay[0][2] > INT32_MAX) return 1; a.qsb = o.lay[0][0]; a.qsh = (int)o.lay[0][1]; a.qsr = (int)o.lay[0][2]; }
	if (o.lay[1][0]) { if (o.lay[1][1] > INT32_MAX || o.lay[1][2] > INT32_MAX) return 1; a.ksb = o.lay[1][0]; a.ksh = (int)o.lay[1][1]; a.ksr = (int)o.lay[1][2]; }
	if (o.lay[2][0]) { if (o.lay[2][1] > INT32_MAX || o.lay[2][2] > INT32_MAX) return 1; a.vsb = o.lay[2][0]; a.vsh = (int)o.lay[2][1]; a.vsr = (int)o.lay[2][2]; }
	cudaStream_t st = ctx->stream();
	a.causal = o.causal ? 1 : 0;
	a.in16 = o.attn_bf16 && (o.io16 & 1); a.out16 = o.attn_bf16 && (o.io16 & 4);
	a.lse = o.attn_lse && o.attn_bf16 ? lse : nullptr;
	if (o.causal && o.Sk < o.T) return 1;
	if (o.v_scale && !o.attn_bf16) {   /* (compiler 4) v's scale: its largest magnitude per sample and key head, in the operation's scratch */
		size_t need[SCRATCH_SLOTS];
		void *at[SCRATCH_SLOTS];
		scratch_need(o, need);
		if (!scratch_parts(ctx->device, need, at) || !at[1]) return 1;
		vis_absmax<<<(unsigned)(o.B * o.Hk * AG_SPLIT), 256, 0, st>>>(v, a.vsb, a.vsh, a.vsr, (int)o.Hk, (int)o.Sk, (int)D, (float *)at[1]);
		a.vc = (const float *)at[1];
	}
	switch (o.D) {
	case 32: attention_launch<4>(a, o.B, st, o.attn_bf16); break;
	case 40: attention_launch<5>(a, o.B, st, o.attn_bf16); break;
	case 48: attention_launch<6>(a, o.B, st, o.attn_bf16); break;
	case 64: attention_launch<8>(a, o.B, st, o.attn_bf16); break;
	case 80: attention_launch<10>(a, o.B, st, o.attn_bf16); break;
	case 96: attention_launch<12>(a, o.B, st, o.attn_bf16); break;
	case 128: attention_launch<16>(a, o.B, st, o.attn_bf16); break;
	case 160: attention_launch<20>(a, o.B, st, o.attn_bf16); break;
	default: return 1;
	}
	return 0;
}

/* ---- attention's gradient, fused (widen round 7): dq, dk and dv of softmax(q k^T scale) v without the probabilities in memory ----
 * The algorithm of FlashAttention-2's backward (Dao, 2023), in four kernels on the stream, each on the tensor cores (m16n8k16, Float16 operands,
 * Float32 sums), the scores as the forward kernel computes them (q and k rounded to Float16, their sum times scale log2(e) in Float32):
 * 0. c: per sample and key head, a power of two that brings the largest |dy| of its query heads into (1/2, 1]. The gradients are linear in dy,
 *    so dy c is what is rounded to Float16 and the results are divided by c: a loss's dy (a mean over many tokens: 1e-6 and less) keeps
 *    Float16's precision instead of falling into its subnormals.
 * 1. per block of 64 queries, over the keys: the online row maximum m and sum l of 2^(s - m) (as the forward), and alongside them
 *    sum_j 2^(s_j - m) dP_j with dP = dy v^T (rescaled with l). Out: lse = m + log2(l) and Dr = sum_j P_j dP_j, which is rowsum(dy o) without o.
 * 2. per block of 64 keys (a warp 16), over the query heads of its key head and their queries in tiles of 32: P^T = 2^(s^T - lse) again,
 *    dP^T = v dy^T, dS^T = P^T (dP^T - Dr); dv += P^T dy, dk += dS^T q. A key head's dk and dv are summed over its query heads in the block's
 *    registers: written once, no atomics.
 * 3. per block of 64 queries, over the keys again: P and dS as in 2 by rows, dq += dS k. dq has its own pass (three products again instead
 *    of one product and atomic sums in 2): the same sums in the same order on every run, deterministic plans or not.
 * The causal mask (key j seen by query i where j <= i + S - T) skips the tiles above the diagonal. lse, Dr and c are kept after dq, dk and dv
 * in the node's result (one buffer: [dq | dk | dv | lse | Dr | the largest |dy| of pass 0's pieces]). */
/* (widen round 14) where a tensor's rows are: row r of head h of sample b at b sb + h sh + r sr floats (D contiguous). [B, H, T, D] as it is, or the
 * model's [B, T, H, D] before its permute to heads first (and the gradients' after the permute back): read and written there, no copies */
struct AgLay { int64_t sb, sh, sr; };
struct AgArgs { const void *q, *k, *v, *dy; float *dq, *dk, *dv, *lse, *dr, *cs; int H, Hk, T, S, causal; float scale_log2, scale; AgLay lq, lk, lv, ldy, ldq, ldk, ldv;
	int gs; float *pk; int64_t nk; const float *cv; int in16, r16, o16; const void *o; AgLay lo; int oi16; };   /* (o, lo, oi16: VisOp::ag_fw's forward result) */   /* (in16, compiler 4 autocast: q, k, v and dy in BFloat16) */   /* (widen round 14) gs > 1: pass 2's blocks split a key head's query heads gs ways, each its own partial dk and dv in pk
	                                     * ([gs][dk, dv][B, Hk, S, D], nk = B Hk S D), summed in order by vag_sum */
__device__ __forceinline__ int64_t ag_at(const AgLay &l, int b, int h) { return (int64_t)b * l.sb + (int64_t)h * l.sh; }


/* (compiler 4, autocast) r16: the gradients of BFloat16 q, k and v are BFloat16 values, as torch's (held in Float32: rounded as they are written) */
__device__ __forceinline__ float ag_r16(float x, int r16) { return r16 ? __bfloat162float(__float2bfloat16(x)) : x; }
/* (compiler 4, autocast) o16: dq, dk and dv stored as BFloat16 (p then the BFloat16 elements' base, i an element's index), as torch's flash backward
 * stores them; else two Float32 */
__device__ __forceinline__ void ag_st2(float *p, int64_t i, float x, float y, int o16)
{
	if (o16) *(__nv_bfloat162 *)((__nv_bfloat16 *)p + i) = __floats2bfloat162_rn(x, y);
	else *(float2 *)(p + i) = make_float2(x, y);
}

__global__ void vag_scale(const AgArgs a, int D)   /* a sample's key head: its query heads' dy, G T D values, in AG_SPLIT pieces */
{
	const int G = a.H / a.Hk, bk = blockIdx.x / AG_SPLIT, b = bk / a.Hk, hk = bk % a.Hk;
	const int64_t n = (int64_t)G * a.T * D, per = (n + AG_SPLIT - 1) / AG_SPLIT, from = (int64_t)(blockIdx.x % AG_SPLIT) * per, to = min(n, from + per);
	float m = 0.0f;
	for (int64_t i = from + threadIdx.x; i < to; i += blockDim.x) {
		const int64_t row = i / D;
		m = fmaxf(m, fabsf(((const float *)a.dy)[ag_at(a.ldy, b, hk * G + (int)(row / a.T)) + row % a.T * a.ldy.sr + i % D]));
	}
	float *part = a.cs;
	for (int o = 16; o; o /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
	__shared__ float w[32];
	if (threadIdx.x % 32 == 0) w[threadIdx.x / 32] = m;
	__syncthreads();
	if (threadIdx.x == 0) {
		for (int i = 1; i < (int)blockDim.x / 32; i++) m = fmaxf(m, w[i]);
		part[blockIdx.x] = m;
	}
}


/* (compiler 4) VisOp::ag_fw: Dr = rowsum(dy o) from the forward's result, a warp a row (FlashAttention-2's dot_do_o), in place of pass 1 */
__global__ void vag_dot(const AgArgs a, int D, int64_t rows)
{
	const int64_t w = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
	const int lane = threadIdx.x % 32;
	if (w >= rows) return;
	const int r = (int)(w % a.T), bh = (int)(w / a.T), h = bh % a.H, b = bh / a.H;
	const int64_t dy = ag_at(a.ldy, b, h) + r * a.ldy.sr, o = ag_at(a.lo, b, h) + r * a.lo.sr;
	float s = 0.0f;
	for (int d = 2 * lane; d < D; d += 64) { const float2 x = at_ld2(a.dy, dy + d, a.in16), y = at_ld2(a.o, o + d, a.oi16); s += x.x * y.x + x.y * y.y; }
	for (int m = 16; m; m /= 2) s += __shfl_xor_sync(0xffffffffu, s, m);
	if (lane == 0) a.dr[w] = s;
}

/* passes 1 (DQ false: lse and Dr) and 3 (DQ true: dq) */
template <int NV, bool DQ, bool BF> __global__ void __launch_bounds__(128) vag_rows(const AgArgs a)
{
	constexpr int D = 8 * NV, KS = (NV + 1) / 2, KR = 16 * KS + 8, VR = AT_KT + 8;
	const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
	const int qblocks = (a.T + 63) / 64;
	const int qb = blockIdx.x % qblocks, bh = blockIdx.x / qblocks, h = bh % a.H, b = bh / a.H, hk = h / (a.H / a.Hk);
	const int64_t qo = ((int64_t)b * a.H + h) * a.T;
	const int64_t q = ag_at(a.lq, b, h), dy = ag_at(a.ldy, b, h), k = ag_at(a.lk, b, hk), v = ag_at(a.lv, b, hk);   /* (element offsets) */
	const float c = BF ? 1.0f : vag_c(a.cs + (int64_t)(b * a.Hk + hk) * AG_SPLIT);   /* (BF: no scale of dy) */
	const float cvv = !BF && a.cv ? vag_c(a.cv + (int64_t)(b * a.Hk + hk) * AG_SPLIT) : 1.0f;   /* (compiler 4: v's power of two, as the forward's) */
	__shared__ __align__(16) typename AtE<BF>::T sk[AT_KT * KR];
	__shared__ __align__(16) typename AtE<BF>::T sv[AT_KT * KR];
	__shared__ __align__(16) typename AtE<BF>::T skt[DQ ? D * VR : 2];
	const int r0 = (qb * 4 + warp) * 16 + g, r1 = r0 + 8, off = a.S - a.T;
	uint32_t qa[KS][4], da[KS][4];   /* q and dy c: A operands of the rows r0 and r1 */
#pragma unroll
	for (int ks = 0; ks < KS; ks++) {
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int row = e & 1 ? r1 : r0, d = 16 * ks + 2 * t + (e & 2 ? 8 : 0);
			float2 x = make_float2(0.0f, 0.0f), y = x;
			if (row < a.T && d < D) { x = at_ld2(a.q, q + row * a.lq.sr + d, a.in16); y = at_ld2(a.dy, dy + row * a.ldy.sr + d, a.in16); }
			qa[ks][e] = at_h2<BF>(x.x, x.y); da[ks][e] = at_h2<BF>(y.x * c, y.y * c);
		}
	}
	float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f, e0 = 0.0f, e1 = 0.0f;   /* (pass 1) */
	float L0 = INFINITY, L1 = INFINITY, D0 = 0.0f, D1 = 0.0f;                           /* (pass 3: rows past T have no probabilities) */
	float o[DQ ? NV : 1][4];
	if (DQ) {
		if (r0 < a.T) { L0 = a.lse[qo + r0]; D0 = a.dr[qo + r0]; }
		if (r1 < a.T) { L1 = a.lse[qo + r1]; D1 = a.dr[qo + r1]; }
#pragma unroll
		for (int n = 0; n < (DQ ? NV : 1); n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
	}
	const int kend = a.causal ? min(a.S, min(a.T, qb * 64 + 64) + off) : a.S;   /* (the keys the block's last row sees) */
	for (int kt = 0; kt < kend; kt += AT_KT) {
		__syncthreads();
		for (int i = threadIdx.x; i < AT_KT * D / 2; i += 128) {
			const int key = i / (D / 2), d = (i % (D / 2)) * 2;
			float2 kv = make_float2(0.0f, 0.0f), vv = kv;
			if (kt + key < a.S) { kv = at_ld2(a.k, k + (kt + key) * a.lk.sr + d, a.in16); vv = at_ld2(a.v, v + (kt + key) * a.lv.sr + d, a.in16); }
			*(uint32_t *)&sk[key * KR + d] = at_h2<BF>(kv.x, kv.y);
			*(uint32_t *)&sv[key * KR + d] = at_h2<BF>(vv.x * cvv, vv.y * cvv);
			if (DQ) { skt[d * VR + key] = at_1<BF>(kv.x); skt[(d + 1) * VR + key] = at_1<BF>(kv.y); }
		}
		if (16 * KS > D) for (int i = threadIdx.x; i < AT_KT * (16 * KS - D); i += 128) {
			const int at = (i / (16 * KS - D)) * KR + D + i % (16 * KS - D);
			sk[at] = sv[at] = at_1<BF>(0.0f);
		}
		__syncthreads();
#pragma unroll
		for (int j = 0; j < AT_KT; j += 16) {
			if (kt + j >= kend) break;
			float sa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sb[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, pa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, pb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
			for (int ks = 0; ks < KS; ks++) {
				const uint32_t *ka = (const uint32_t *)&sk[(j + g) * KR + 16 * ks + 2 * t], *kb = (const uint32_t *)&sk[(j + 8 + g) * KR + 16 * ks + 2 * t];
				const uint32_t *va = (const uint32_t *)&sv[(j + g) * KR + 16 * ks + 2 * t], *vb = (const uint32_t *)&sv[(j + 8 + g) * KR + 16 * ks + 2 * t];
				at_mma<BF>(sa, qa[ks], ka[0], ka[4]); at_mma<BF>(sb, qa[ks], kb[0], kb[4]);
				at_mma<BF>(pa, da[ks], va[0], va[4]); at_mma<BF>(pb, da[ks], vb[0], vb[4]);
			}
			/* row r0: [0..3], row r1: [4..7]; the keys kt + j + 2 t (+ 1), + 8 (+ 9) */
			float x[8] = { sa[0], sa[1], sb[0], sb[1], sa[2], sa[3], sb[2], sb[3] }, y[8] = { pa[0], pa[1], pb[0], pb[1], pa[2], pa[3], pb[2], pb[3] };
			const int c0 = kt + j + 2 * t, keys[4] = { c0, c0 + 1, c0 + 8, c0 + 9 };
#pragma unroll
			for (int i = 0; i < 4; i++) {
				x[i] *= a.scale_log2; x[4 + i] *= a.scale_log2;
				if (keys[i] >= a.S || (a.causal && keys[i] > r0 + off)) x[i] = -INFINITY;
				if (keys[i] >= a.S || (a.causal && keys[i] > r1 + off)) x[4 + i] = -INFINITY;
			}
			if (!DQ) {
				float t0 = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3])), t1 = fmaxf(fmaxf(x[4], x[5]), fmaxf(x[6], x[7]));
				t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
				t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
				const float n0 = fmaxf(m0, t0), n1 = fmaxf(m1, t1), f0 = exp2f(m0 - n0), f1 = exp2f(m1 - n1);   /* (key 0 is seen by every row: n finite from the first tile) */
				float s0 = 0.0f, s1 = 0.0f, w0 = 0.0f, w1 = 0.0f;
#pragma unroll
				for (int i = 0; i < 4; i++) {
					const float p0 = exp2f(x[i] - n0), p1 = exp2f(x[4 + i] - n1);
					s0 += p0; s1 += p1;
					if (p0 != 0.0f) w0 += p0 * y[i];   /* (a key not seen adds nothing, also where its dP is not finite) */
					if (p1 != 0.0f) w1 += p1 * y[4 + i];
				}
				l0 = l0 * f0 + s0; l1 = l1 * f1 + s1; e0 = e0 * f0 + w0; e1 = e1 * f1 + w1;
				m0 = n0; m1 = n1;
			} else {
				float ds[8];
#pragma unroll
				for (int i = 0; i < 4; i++) {
					const float p0 = exp2f(x[i] - L0), p1 = exp2f(x[4 + i] - L1);
					ds[i] = p0 != 0.0f ? p0 * (y[i] - D0) : 0.0f;
					ds[4 + i] = p1 != 0.0f ? p1 * (y[4 + i] - D1) : 0.0f;
				}
				const uint32_t fa[4] = { at_h2<BF>(ds[0], ds[1]), at_h2<BF>(ds[4], ds[5]), at_h2<BF>(ds[2], ds[3]), at_h2<BF>(ds[6], ds[7]) };
#pragma unroll
				for (int n = 0; n < (DQ ? NV : 1); n++) {
					const uint32_t *kb = (const uint32_t *)&skt[(8 * n + g) * VR + j + 2 * t];
					at_mma<BF>(o[n], fa, kb[0], kb[4]);
				}
			}
		}
	}
	if (!DQ) {
		l0 += __shfl_xor_sync(0xffffffffu, l0, 1); l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
		l1 += __shfl_xor_sync(0xffffffffu, l1, 1); l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
		e0 += __shfl_xor_sync(0xffffffffu, e0, 1); e0 += __shfl_xor_sync(0xffffffffu, e0, 2);
		e1 += __shfl_xor_sync(0xffffffffu, e1, 1); e1 += __shfl_xor_sync(0xffffffffu, e1, 2);
		if (t == 0 && r0 < a.T) { a.lse[qo + r0] = m0 + log2f(l0); a.dr[qo + r0] = e0 / l0; }
		if (t == 0 && r1 < a.T) { a.lse[qo + r1] = m1 + log2f(l1); a.dr[qo + r1] = e1 / l1; }
	} else {
		const float f = a.scale / (c * cvv);   /* (dS, so dq, is linear in dy and in v) */
		const int64_t dq = ag_at(a.ldq, b, h);
#pragma unroll
		for (int n = 0; n < (DQ ? NV : 1); n++) {
			if (r0 < a.T) ag_st2(a.dq, dq + r0 * a.ldq.sr + 8 * n + 2 * t, ag_r16(o[n][0] * f, a.r16), ag_r16(o[n][1] * f, a.r16), a.o16);
			if (r1 < a.T) ag_st2(a.dq, dq + r1 * a.ldq.sr + 8 * n + 2 * t, ag_r16(o[n][2] * f, a.r16), ag_r16(o[n][3] * f, a.r16), a.o16);
		}
	}
}

/* pass 2: dk and dv, a block per 64 keys of a sample's key head */
constexpr int AG_QT = 32;
template <int NV, bool BF> __global__ void __launch_bounds__(128) vag_cols(const AgArgs a)
{
	constexpr int D = 8 * NV, KS = (NV + 1) / 2, KR = 16 * KS + 8, QR = AG_QT + 8;
	const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = lane / 4, t = lane % 4;
	const int kblocks = (a.S + 63) / 64, per = gridDim.x / kblocks;
	/* (widen round 14) the blocks of the first keys first: with a causal mask they see the most queries (the longest blocks start first, not last) */
	const int kb = blockIdx.x / per, rest = blockIdx.x % per, split = rest % a.gs, bh = rest / a.gs, hk = bh % a.Hk, b = bh / a.Hk, G = a.H / a.Hk;
	const int h0 = split * G / a.gs, h1 = (split + 1) * G / a.gs;
	const float c = BF ? 1.0f : vag_c(a.cs + (int64_t)(b * a.Hk + hk) * AG_SPLIT);   /* (BF: no scale of dy) */
	const float cvv = !BF && a.cv ? vag_c(a.cv + (int64_t)(b * a.Hk + hk) * AG_SPLIT) : 1.0f;
	__shared__ __align__(16) typename AtE<BF>::T sq[AG_QT * KR];
	__shared__ __align__(16) typename AtE<BF>::T sd[AG_QT * KR];
	__shared__ __align__(16) typename AtE<BF>::T sqt[D * QR];
	__shared__ __align__(16) typename AtE<BF>::T sdt[D * QR];
	__shared__ float slse[AG_QT], sdr[AG_QT];
	const int k0 = (kb * 4 + warp) * 16 + g, k1 = k0 + 8, off = a.S - a.T;
	uint32_t ka[KS][4], va[KS][4];   /* this warp's keys and values: A operands of the rows k0 and k1 */
#pragma unroll
	for (int ks = 0; ks < KS; ks++) {
#pragma unroll
		for (int e = 0; e < 4; e++) {
			const int row = e & 1 ? k1 : k0, d = 16 * ks + 2 * t + (e & 2 ? 8 : 0);
			float2 x = make_float2(0.0f, 0.0f), y = x;
			if (row < a.S && d < D) { x = at_ld2(a.k, ag_at(a.lk, b, hk) + row * a.lk.sr + d, a.in16); y = at_ld2(a.v, ag_at(a.lv, b, hk) + row * a.lv.sr + d, a.in16); }
			ka[ks][e] = at_h2<BF>(x.x, x.y); va[ks][e] = at_h2<BF>(y.x * cvv, y.y * cvv);
		}
	}
	float dk[NV][4], dv[NV][4];
#pragma unroll
	for (int n = 0; n < NV; n++) for (int e = 0; e < 4; e++) dk[n][e] = dv[n][e] = 0.0f;
	const int q0 = a.causal ? max(0, kb * 64 - off) / AG_QT * AG_QT : 0;   /* (the first query that sees one of the block's keys) */
	for (int hh = h0; hh < h1; hh++) {
		const int64_t qo = ((int64_t)b * a.H + (int64_t)hk * G + hh) * a.T;
		const int64_t q = ag_at(a.lq, b, hk * G + hh), dy = ag_at(a.ldy, b, hk * G + hh);
		for (int qt = q0; qt < a.T; qt += AG_QT) {
			__syncthreads();
			for (int i = threadIdx.x; i < AG_QT * D / 2; i += 128) {
				const int row = i / (D / 2), d = (i % (D / 2)) * 2;
				float2 x = make_float2(0.0f, 0.0f), y = x;
				if (qt + row < a.T) { x = at_ld2(a.q, q + (qt + row) * a.lq.sr + d, a.in16); y = at_ld2(a.dy, dy + (qt + row) * a.ldy.sr + d, a.in16); y.x *= c; y.y *= c; }
				*(uint32_t *)&sq[row * KR + d] = at_h2<BF>(x.x, x.y);
				*(uint32_t *)&sd[row * KR + d] = at_h2<BF>(y.x, y.y);
				sqt[d * QR + row] = at_1<BF>(x.x); sqt[(d + 1) * QR + row] = at_1<BF>(x.y);
				sdt[d * QR + row] = at_1<BF>(y.x); sdt[(d + 1) * QR + row] = at_1<BF>(y.y);
			}
			if (16 * KS > D) for (int i = threadIdx.x; i < AG_QT * (16 * KS - D); i += 128) {
				const int at = (i / (16 * KS - D)) * KR + D + i % (16 * KS - D);
				sq[at] = sd[at] = at_1<BF>(0.0f);
			}
			for (int i = threadIdx.x; i < AG_QT; i += 128) {
				slse[i] = qt + i < a.T ? a.lse[qo + qt + i] : INFINITY;   /* (no probabilities past T) */
				sdr[i] = qt + i < a.T ? a.dr[qo + qt + i] : 0.0f;
			}
			__syncthreads();
#pragma unroll
			for (int j = 0; j < AG_QT; j += 16) {
				if (qt + j >= a.T) break;
				float sa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, sb[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, pa[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, pb[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
#pragma unroll
				for (int ks = 0; ks < KS; ks++) {
					const uint32_t *qa = (const uint32_t *)&sq[(j + g) * KR + 16 * ks + 2 * t], *qb = (const uint32_t *)&sq[(j + 8 + g) * KR + 16 * ks + 2 * t];
					const uint32_t *da = (const uint32_t *)&sd[(j + g) * KR + 16 * ks + 2 * t], *db = (const uint32_t *)&sd[(j + 8 + g) * KR + 16 * ks + 2 * t];
					at_mma<BF>(sa, ka[ks], qa[0], qa[4]); at_mma<BF>(sb, ka[ks], qb[0], qb[4]);
					at_mma<BF>(pa, va[ks], da[0], da[4]); at_mma<BF>(pb, va[ks], db[0], db[4]);
				}
				/* key k0: [0..3], key k1: [4..7]; the queries qt + j + 2 t (+ 1), + 8 (+ 9) */
				const float x[8] = { sa[0], sa[1], sb[0], sb[1], sa[2], sa[3], sb[2], sb[3] }, y[8] = { pa[0], pa[1], pb[0], pb[1], pa[2], pa[3], pb[2], pb[3] };
				const int cq[4] = { j + 2 * t, j + 2 * t + 1, j + 2 * t + 8, j + 2 * t + 9 };
				float p[8], ds[8];
#pragma unroll
				for (int i = 0; i < 4; i++) {
					const float L = slse[cq[i]], Dd = sdr[cq[i]];
					const int qr = qt + cq[i];
					p[i] = a.causal && k0 > qr + off ? 0.0f : exp2f(x[i] * a.scale_log2 - L);
					p[4 + i] = a.causal && k1 > qr + off ? 0.0f : exp2f(x[4 + i] * a.scale_log2 - L);
					ds[i] = p[i] != 0.0f ? p[i] * (y[i] - Dd) : 0.0f;
					ds[4 + i] = p[4 + i] != 0.0f ? p[4 + i] * (y[4 + i] - Dd) : 0.0f;
				}
				const uint32_t fp[4] = { at_h2<BF>(p[0], p[1]), at_h2<BF>(p[4], p[5]), at_h2<BF>(p[2], p[3]), at_h2<BF>(p[6], p[7]) };
				const uint32_t fs[4] = { at_h2<BF>(ds[0], ds[1]), at_h2<BF>(ds[4], ds[5]), at_h2<BF>(ds[2], ds[3]), at_h2<BF>(ds[6], ds[7]) };
#pragma unroll
				for (int n = 0; n < NV; n++) {
					const uint32_t *db = (const uint32_t *)&sdt[(8 * n + g) * QR + j + 2 * t], *qb = (const uint32_t *)&sqt[(8 * n + g) * QR + j + 2 * t];
					at_mma<BF>(dv[n], fp, db[0], db[4]);
					at_mma<BF>(dk[n], fs, qb[0], qb[4]);
				}
			}
		}
	}
	const float fk = a.scale / (c * cvv), fv = 1.0f / c;   /* (dv = P^T dy: not v's) */
	const AgLay pl = { (int64_t)a.Hk * a.S * D, (int64_t)a.S * D, D };
	const bool parts = a.gs > 1;
	float *dkb = parts ? a.pk + 2 * split * a.nk : a.dk, *dvb = parts ? a.pk + (2 * split + 1) * a.nk : a.dv;
	const int64_t dko = parts ? ag_at(pl, b, hk) : ag_at(a.ldk, b, hk), dvo = parts ? ag_at(pl, b, hk) : ag_at(a.ldv, b, hk);
	const int64_t rk = parts ? D : a.ldk.sr, rv = parts ? D : a.ldv.sr;
	const int r16 = parts ? 0 : a.r16, o16 = parts ? 0 : a.o16;   /* (partials: rounded once summed, vag_sum; Float32 there) */
#pragma unroll
	for (int n = 0; n < NV; n++) {
		if (k0 < a.S) { ag_st2(dkb, dko + k0 * rk + 8 * n + 2 * t, ag_r16(dk[n][0] * fk, r16), ag_r16(dk[n][1] * fk, r16), o16); ag_st2(dvb, dvo + k0 * rv + 8 * n + 2 * t, ag_r16(dv[n][0] * fv, r16), ag_r16(dv[n][1] * fv, r16), o16); }
		if (k1 < a.S) { ag_st2(dkb, dko + k1 * rk + 8 * n + 2 * t, ag_r16(dk[n][2] * fk, r16), ag_r16(dk[n][3] * fk, r16), o16); ag_st2(dvb, dvo + k1 * rv + 8 * n + 2 * t, ag_r16(dv[n][2] * fv, r16), ag_r16(dv[n][3] * fv, r16), o16); }
	}
}

/* (widen round 14) dk and dv: the gs partials of pass 2 summed in their order (the same bits every run), into the results' layout */
__global__ void vag_sum(const AgArgs a, int D)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= 2 * a.nk) return;
	const int64_t e = i % a.nk, row = e / D;
	const int which = (int)(i / a.nk), r = (int)(row % a.S), bh = (int)(row / a.S);
	float acc = 0.0f;
	for (int sp = 0; sp < a.gs; sp++) acc += a.pk[(2 * sp + which) * a.nk + e];
	const AgLay &l = which ? a.ldv : a.ldk;
	const int64_t at = ag_at(l, bh / a.Hk, bh % a.Hk) + r * l.sr + e % D;
	if (a.o16) ((__nv_bfloat16 *)(which ? a.dv : a.dk))[at] = __float2bfloat16(acc);
	else (which ? a.dv : a.dk)[at] = ag_r16(acc, a.r16);
}

template <int NV, bool BF> void attention_grad_launch_t(const AgArgs &a, int64_t B, cudaStream_t st)
{
	const unsigned rows = (unsigned)(B * a.H * ((a.T + 63) / 64)), cols = (unsigned)(B * a.Hk * a.gs * ((a.S + 63) / 64));
	if (a.o) { const int64_t n = B * a.H * a.T; vag_dot<<<(unsigned)((n * 32 + 255) / 256), 256, 0, st>>>(a, 8 * NV, n); }   /* (lse: the forward's) */
	else vag_rows<NV, false, BF><<<rows, 128, 0, st>>>(a);
	vag_cols<NV, BF><<<cols, 128, 0, st>>>(a);
	if (a.gs > 1) vag_sum<<<blocks(2 * a.nk), 256, 0, st>>>(a, 8 * NV);
	vag_rows<NV, true, BF><<<rows, 128, 0, st>>>(a);
}
template <int NV> void attention_grad_launch(const AgArgs &a, int64_t B, cudaStream_t st, bool bf)
{
	if (bf) attention_grad_launch_t<NV, true>(a, B, st); else attention_grad_launch_t<NV, false>(a, B, st);
}

/* q [B, H, T, D], k and v [B, Hk, S, D], dy [B, H, T, D] (Float32; each contiguous, or [B, T, H, D] where its *_rows_first says); out: dq, dk, dv in their
 * shapes (out_rows_first: [B, T, H, D], [B, S, Hk, D]), then lse and Dr [B, H, T], pass 0's pieces [B, Hk, AG_SPLIT] */
int attention_grad(ggml_backend_cuda_context *ctx, const VisOp &o, const float *q, const float *k, const float *v, const float *dy, float *out, const void *fo, const float *flse)
{
	const int64_t D = o.D, nq = o.B * o.Hq * o.T * D, nk = o.B * o.Hk * o.Sk * D, nr = o.B * o.Hq * o.T;
	if (o.Hq * o.T * D > INT32_MAX || o.Hk * o.Sk * D > INT32_MAX || o.Hq % o.Hk) return 1;
	AgArgs a = { q, k, v, dy, out, out + nq, out + nq + nk, out + nq + 2 * nk, out + nq + 2 * nk + nr, out + nq + 2 * nk + 2 * nr,
		(int)o.Hq, (int)o.Hk, (int)o.T, (int)o.Sk, o.causal ? 1 : 0, o.attn_scale * 1.4426950408889634f, o.attn_scale };
	auto lay = [D](int64_t H, int64_t R, bool rows_first) { return rows_first ? AgLay{ R * H * D, D, H * D } : AgLay{ H * R * D, R * D, D }; };
	a.lq = lay(o.Hq, o.T, o.q_rows_first); a.ldy = lay(o.Hq, o.T, o.dy_rows_first); a.lk = lay(o.Hk, o.Sk, o.k_rows_first); a.lv = lay(o.Hk, o.Sk, o.v_rows_first);
	AgLay *given[4] = { &a.lq, &a.lk, &a.lv, &a.ldy };
	for (int j = 0; j < 4; j++) if (o.lay[j][0]) *given[j] = AgLay{ o.lay[j][0], o.lay[j][1], o.lay[j][2] };
	a.ldq = lay(o.Hq, o.T, o.out_rows_first); a.ldk = a.ldv = lay(o.Hk, o.Sk, o.out_rows_first);
	if (o.out_packed) {   /* (compiler 4) one [B, rows, (Hq + 2 Hk) D]: dq, then dk, then dv in each row */
		const int64_t W = (o.Hq + 2 * o.Hk) * D;
		a.ldq = a.ldk = a.ldv = AgLay{ o.T * W, D, W };
		a.dk = out + o.Hq * D; a.dv = out + (o.Hq + o.Hk) * D;
	}
	/* (compiler 4, autocast) io16 16: dq, dk and dv stored as BFloat16, at the same element offsets from the result's start (the rest of their
	 * Float32 room unused: lse, Dr and the pieces where they were) */
	a.o16 = o.attn_bf16 && (o.io16 & 16);
	if (a.o16) {
		__nv_bfloat16 *b16 = (__nv_bfloat16 *)out;
		a.dq = (float *)(b16 + (a.dq - out)); a.dk = (float *)(b16 + (a.dk - out)); a.dv = (float *)(b16 + (a.dv - out));
	}
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	a.gs = ag_splits(o); a.pk = (float *)at[0]; a.nk = nk;
	a.in16 = o.attn_bf16 && (o.io16 & 1); a.r16 = o.attn_bf16 && (o.io16 & 8);
	if (a.gs > 1 && !a.pk) return 1;
	if (o.ag_fw && o.attn_bf16 && fo && flse) {   /* (the forward's o and its lse) */
		a.o = fo; a.lo = o.ag_o_rows ? AgLay{ o.T * o.Hq * D, D, o.Hq * D } : AgLay{ o.Hq * o.T * D, o.T * D, D }; a.oi16 = o.ag_o16 ? 1 : 0;
		a.lse = (float *)flse;
	}
	cudaStream_t st = ctx->stream();
	if (!o.attn_bf16) vag_scale<<<(unsigned)(o.B * o.Hk * AG_SPLIT), 256, 0, st>>>(a, (int)D);   /* (BF16: no scales) */
	if (o.v_scale && !o.attn_bf16) {   /* (compiler 4) v's pieces after dy's in the result's last part */
		float *cv = a.cs + o.B * o.Hk * AG_SPLIT;
		vis_absmax<<<(unsigned)(o.B * o.Hk * AG_SPLIT), 256, 0, st>>>((const float *)a.v, a.lv.sb, a.lv.sh, a.lv.sr, (int)o.Hk, (int)o.Sk, (int)D, cv);
		a.cv = cv;
	}
	switch (o.D) {
	case 32: attention_grad_launch<4>(a, o.B, st, o.attn_bf16); break;
	case 40: attention_grad_launch<5>(a, o.B, st, o.attn_bf16); break;
	case 48: attention_grad_launch<6>(a, o.B, st, o.attn_bf16); break;
	case 64: attention_grad_launch<8>(a, o.B, st, o.attn_bf16); break;
	case 80: attention_grad_launch<10>(a, o.B, st, o.attn_bf16); break;
	case 96: attention_grad_launch<12>(a, o.B, st, o.attn_bf16); break;
	case 128: attention_grad_launch<16>(a, o.B, st, o.attn_bf16); break;
	default: return 1;
	}
	return 0;
}

/* ---- cross entropy over a vocabulary (widen round 7): the loss and its gradient of logits [N rows][V] from the targets as they are ----
 * ggml's kernels take the labels one-hot ([V, N] Float32), which the graph built in five passes over the logits' size (a repeat of the
 * class indices, a subtraction, abs, step, scale) before ggml's own two: SmolLM2's 4096 x 49152 logits spent about 40 ms of a 0.33 s step there.
 * Here a block a row: its maximum and sum of exp(x - max) online (one read), then the loss lse - x[target], or for the gradient a second read
 * writing (exp(x - lse) - [v = target]) times dy / (the rows that count) (the mean) or dy (the sum). A target below 0 is a row that does not
 * count (ignore_index: no loss, no gradient, not in the mean's count). The rows' losses are summed by one block in a fixed order (the same
 * bits every run). Float32 throughout; logits in Float32 or BFloat16 (read as they are, no widened copy). */
template <typename T> __device__ __forceinline__ float vce_ld(const T *p, int64_t i);
template <> __device__ __forceinline__ float vce_ld<float>(const float *p, int64_t i) { return p[i]; }
template <> __device__ __forceinline__ float vce_ld<uint16_t>(const uint16_t *p, int64_t i) { return __uint_as_float((uint32_t)p[i] << 16); }

/* the row's log-sum-exp, every thread of the block (256 threads) */
template <typename T> __device__ float vce_lse(const T *x, int64_t V)
{
	float m = -INFINITY, s = 0.0f;
	for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
		const float y = vce_ld(x, v);
		if (y > m) { s = s * expf(m - y) + 1.0f; m = y; } else s += expf(y - m);   /* (m = -inf at first: 0 * 0 + 1) */
	}
	__shared__ float sm[32], ss[32];
	for (int o = 16; o; o /= 2) {
		const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o), n = fmaxf(m, m2);
		s = (n == -INFINITY ? 0.0f : s * expf(m - n) + s2 * expf(m2 - n)); m = n;
	}
	if (threadIdx.x % 32 == 0) { sm[threadIdx.x / 32] = m; ss[threadIdx.x / 32] = s; }
	__syncthreads();
	if (threadIdx.x < 32) {
		const int w = blockDim.x / 32;
		m = threadIdx.x < w ? sm[threadIdx.x] : -INFINITY; s = threadIdx.x < w ? ss[threadIdx.x] : 0.0f;
		for (int o = 16; o; o /= 2) {
			const float m2 = __shfl_xor_sync(0xffffffffu, m, o), s2 = __shfl_xor_sync(0xffffffffu, s, o), n = fmaxf(m, m2);
			s = (n == -INFINITY ? 0.0f : s * expf(m - n) + s2 * expf(m2 - n)); m = n;
		}
		if (threadIdx.x == 0) sm[0] = m + logf(s);
	}
	__syncthreads();
	const float r = sm[0];
	__syncthreads();   /* (sm is read before a later call writes it) */
	return r;
}

template <typename T> __global__ void vce_rows(const T *l, const float *tk, float *loss, int64_t V)
{
	const T *x = l + (int64_t)blockIdx.x * V;
	const float lse = vce_lse(x, V), t = tk[blockIdx.x];
	if (threadIdx.x == 0) loss[blockIdx.x] = t >= 0.0f ? lse - vce_ld(x, (int64_t)t) : 0.0f;
}

/* one block: the rows that count, and out = (the sum of the rows' losses, or dy) times 1 (the sum) or 1 / the count (the mean) */
__global__ void vce_total(const float *loss, const float *tk, const float *dy, float *out, int64_t N, bool sum)
{
	float a = 0.0f, c = 0.0f;
	for (int64_t r = threadIdx.x; r < N; r += blockDim.x) { if (loss) a += loss[r]; c += tk[r] >= 0.0f ? 1.0f : 0.0f; }
	__shared__ float sa[32], sc[32];
	for (int o = 16; o; o /= 2) { a += __shfl_xor_sync(0xffffffffu, a, o); c += __shfl_xor_sync(0xffffffffu, c, o); }
	if (threadIdx.x % 32 == 0) { sa[threadIdx.x / 32] = a; sc[threadIdx.x / 32] = c; }
	__syncthreads();
	if (threadIdx.x == 0) {
		for (int i = 1; i < (int)blockDim.x / 32; i++) { a += sa[i]; c += sc[i]; }
		out[0] = (loss ? a : dy[0]) * (sum ? 1.0f : 1.0f / c);
	}
}

/* (compiler 4) g16: a BFloat16 copy of the gradient too, rounded as vis_to_bf16 (fuse_bf16_casts()); only: that copy alone */
template <typename T> __global__ void vce_grad(const T *l, const float *tk, const float *scale, float *g, int64_t V, nv_bfloat16 *g16, bool only)
{
	const T *x = l + (int64_t)blockIdx.x * V;
	float *y = g + (int64_t)blockIdx.x * V;
	nv_bfloat16 *y16 = g16 ? g16 + (int64_t)blockIdx.x * V : nullptr;
	const float t = tk[blockIdx.x];
	if (t < 0.0f) {
		for (int64_t v = threadIdx.x; v < V; v += blockDim.x) { if (!only) y[v] = 0.0f; if (y16) y16[v] = __float2bfloat16(0.0f); }
		return;
	}
	const float lse = vce_lse(x, V), sc = scale[0];
	const int64_t ti = (int64_t)t;
	for (int64_t v = threadIdx.x; v < V; v += blockDim.x) {
		const float r = (expf(vce_ld(x, v) - lse) - (v == ti ? 1.0f : 0.0f)) * sc;
		if (!only) y[v] = r;
		if (y16) y16[v] = __float2bfloat16(r);
	}
}

/* forward: srcs logits [N][V] (Float32 or BFloat16), tk [N] (Float32: the target, below 0 a row that does not count); out [N + 1]: the rows'
 * losses, then the result. Gradient: srcs dy [1], logits, tk; out [N V + 1]: the gradient, then dy / the count (or dy); y16_src: its BFloat16 copy */
int cross_entropy(ggml_backend_cuda_context *ctx, const VisOp &o, const ggml_tensor *t)
{
	cudaStream_t st = ctx->stream();
	const bool grad = o.kind == VIS_CROSS_ENTROPY_GRAD, bf = t->src[grad ? 1 : 0]->type == GGML_TYPE_BF16;
	const void *l = t->src[grad ? 1 : 0]->data;
	const float *tk = (const float *)t->src[grad ? 2 : 1]->data;
	float *out = (float *)t->data;
	const int64_t N = o.N, V = o.ce_V;
	if (N > INT32_MAX) return 1;
	if (!grad) {
		if (bf) vce_rows<<<(unsigned)N, 256, 0, st>>>((const uint16_t *)l, tk, out, V); else vce_rows<<<(unsigned)N, 256, 0, st>>>((const float *)l, tk, out, V);
		vce_total<<<1, 1024, 0, st>>>(out, tk, nullptr, out + N, N, o.ce_sum);
	} else {
		vce_total<<<1, 1024, 0, st>>>(nullptr, tk, (const float *)t->src[0]->data, out + N * V, N, o.ce_sum);
		nv_bfloat16 *g16 = o.y16_src ? (nv_bfloat16 *)t->src[o.y16_src]->data : nullptr;
		if (bf) vce_grad<<<(unsigned)N, 256, 0, st>>>((const uint16_t *)l, tk, out + N * V, out, V, g16, o.y16_only);
		else vce_grad<<<(unsigned)N, 256, 0, st>>>((const float *)l, tk, out + N * V, out, V, g16, o.y16_only);
	}
	return 0;
}

}

/* whether the implicit kernel takes a convolution of this geometry (its staged patch and weights fit the block's shared memory) */
extern "C" bool skein_vision_conv_implicit(int64_t KH, int64_t KW, int64_t sh, int64_t sw, int64_t dh, int64_t dw)
{
	return KH * KW <= CV_TAPS && (7 * sw + (KW - 1) * dw + 1) * (7 * sh + (KH - 1) * dh + 1) <= CV_PIX;
}

extern "C" bool skein_vision_attention_has(int64_t D) { return D == 32 || D == 40 || D == 48 || D == 64 || D == 80 || D == 96 || D == 128 || D == 160; }

extern "C" bool skein_vision_attention_grad_has(int64_t D) { return D == 32 || D == 40 || D == 48 || D == 64 || D == 80 || D == 96 || D == 128; }

namespace {

/* ---- conv2d's gradients (widen round 11): per group of G samples (the staging bound), dy's samples side by side (dyt [O][G M]) and x's columns
 * (col [K][G M], as conv2d stages them, Float32), then dw += dyt col^T (one product over all G M positions, accumulated over the groups), the
 * columns' gradient dcol = w^T dyt (into col's memory) and dx from it (col2im: each element of dx sums the columns it was copied into: no atomics,
 * the same result every run) */
/* (widen round 13: T uint16_t, the values rounded to BFloat16 for products at 'medium') */
template <typename T> __device__ __forceinline__ T cg_val(float v) { if constexpr (sizeof(T) == 4) return v; else return to_bf16(v); }

template <typename T> __global__ void cg_dyt(const float *dy, T *t, int O, int64_t M, int64_t GM, int64_t n)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int64_t o = idx / GM, r = idx % GM, g = r / M, m = r % M;
	t[idx] = cg_val<T>(dy[(g * O + o) * M + m]);
}

template <typename T> __global__ void cg_im2col(const float *x, T *a, int64_t M, int64_t GM, int64_t n, ConvGeom g)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int k = (int)(idx / GM);
	const int64_t r = idx % GM, s = r / M, p = r % M;
	const int oh = (int)(p / g.Wo), ow = (int)(p % g.Wo);
	const int kk = g.KH * g.KW, c = k / kk, q = k % kk, i = q / g.KW, j = q % g.KW;
	const int ih = oh * g.sh - g.ph + i * g.dh, iw = ow * g.sw - g.pw + j * g.dw;
	a[idx] = cg_val<T>(ih >= 0 && ih < g.H && iw >= 0 && iw < g.W ? x[((s * g.C + c) * (int64_t)g.H + ih) * g.W + iw] : 0.0f);
}

__global__ void cg_col2im(const float *a, float *dx, int64_t M, int64_t GM, int Ho, int64_t n, ConvGeom g)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int iw = (int)(idx % g.W), ih = (int)(idx / g.W % g.H), c = (int)(idx / ((int64_t)g.W * g.H) % g.C);
	const int64_t s = idx / ((int64_t)g.W * g.H * g.C);
	float acc = 0.0f;
	for (int i = 0; i < g.KH; i++) {
		const int th = ih + g.ph - i * g.dh;
		if (th < 0 || th % g.sh) continue;
		const int oh = th / g.sh;
		if (oh >= Ho) continue;
		for (int j = 0; j < g.KW; j++) {
			const int tw = iw + g.pw - j * g.dw;
			if (tw < 0 || tw % g.sw) continue;
			const int ow = tw / g.sw;
			if (ow >= g.Wo) continue;
			acc += a[((int64_t)(c * g.KH + i) * g.KW + j) * GM + s * M + (int64_t)oh * g.Wo + ow];
		}
	}
	dx[idx] = acc;
}

/* (widen round 13) o.half: dy's samples and x's columns staged in BFloat16 and w given in BFloat16 (the step's precision 'medium': BFloat16
 * operands, Float32 sums, as the forward's), the columns' gradient in Float32 (into the same memory, after dw's product has read the columns) */
int conv2d_grad(ggml_backend_cuda_context *ctx, const VisOp &o, const float *dy, const float *x, const void *w, float *dx, float *dw)
{
	cudaStream_t st = ctx->stream();
	const int64_t K = o.C * o.KH * o.KW, M = o.Ho * o.Wo;
	const int64_t G = std::max<int64_t>(1, std::min<int64_t>(o.N, (int64_t)(2 * STAGE_BYTES / 4) / std::max<int64_t>(1, (K + o.O) * M)));
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	void *a = at[4], *t = at[5];
	cublasHandle_t h = blas(ctx->device);
	if (!a || !t || !h || cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	const ConvGeom g = { (int)o.C, (int)o.H, (int)o.W, (int)o.KH, (int)o.KW, (int)o.sh, (int)o.sw, (int)o.ph, (int)o.pw, (int)o.dh, (int)o.dw, (int)o.Wo };
	const cublasComputeType_t ct = o.half || o.exact ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
	const cudaDataType et = o.half ? CUDA_R_16BF : CUDA_R_32F;
	const cublasGemmAlgo_t algo = o.half ? CUBLAS_GEMM_DEFAULT_TENSOR_OP : CUBLAS_GEMM_DEFAULT;
	const float one = 1.0f, zero = 0.0f;
	for (int64_t n0 = 0; n0 < o.N; n0 += G) {
		const int64_t gn = std::min(G, o.N - n0), GM = gn * M;
		const float *xn = x + n0 * o.C * o.H * o.W;
		if (o.half) {
			cg_dyt<uint16_t><<<blocks(o.O * GM), 256, 0, st>>>(dy + n0 * o.O * M, (uint16_t *)t, (int)o.O, M, GM, o.O * GM);
			cg_im2col<uint16_t><<<blocks(K * GM), 256, 0, st>>>(xn, (uint16_t *)a, M, GM, K * GM, g);
		} else {
			cg_dyt<float><<<blocks(o.O * GM), 256, 0, st>>>(dy + n0 * o.O * M, (float *)t, (int)o.O, M, GM, o.O * GM);
			cg_im2col<float><<<blocks(K * GM), 256, 0, st>>>(xn, (float *)a, M, GM, K * GM, g);
		}
		/* dw [O][K] (column-major K x O) += col (column-major GM x K)^T dyt (column-major GM x O) */
		if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)K, (int)o.O, (int)GM, &one, a, et, (int)GM, t, et, (int)GM, n0 ? &one : &zero, dw, CUDA_R_32F, (int)K,
		                 ct, algo) != CUBLAS_STATUS_SUCCESS) return 1;
		/* dcol (column-major GM x K, Float32) = dyt (GM x O) w (O x K: w [O][K] is column-major K x O, transposed) */
		if (cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_T, (int)GM, (int)K, (int)o.O, &one, t, et, (int)GM, w, et, (int)K, &zero, a, CUDA_R_32F, (int)GM,
		                 ct, algo) != CUBLAS_STATUS_SUCCESS) return 1;
		const int64_t nx = gn * o.C * o.H * o.W;
		cg_col2im<<<blocks(nx), 256, 0, st>>>((const float *)a, dx + n0 * o.C * o.H * o.W, M, GM, (int)o.Ho, nx, g);
	}
	return 0;
}

/* ---- batch_norm (widen round 11): per channel c its N S values x[n][c][s]. Sums in pieces (a block per channel and piece, Float32 within a
 * thread, Float64 across), then the statistics; the mean first, then the sum of squared deviations from it (two passes, as the decomposition) */
constexpr int BN_T = 256;

__device__ double bn_block_sum(double v)
{
	__shared__ double sh[BN_T / 32];
	for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
	if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
	__syncthreads();
	v = threadIdx.x < BN_T / 32 ? sh[threadIdx.x] : 0.0;
	if (threadIdx.x < 32) for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
	__syncthreads();
	return v;
}

/* part[c][p] (and part2): pass 0 the sum of x; pass 1 the sum of (x - mean)^2; pass 2 the sums of dy and of dy (x - mean) */
__global__ void bn_partial(const float *x, const float *dy, const float *mean, double *part, double *part2, int C, int64_t S, int64_t M, int P, int pass)
{
	const int c = blockIdx.x, p = blockIdx.y;
	const int64_t per = (M + P - 1) / P, lo = (int64_t)p * per, hi = min(M, lo + per);
	const float m = pass ? mean[c] : 0.0f;
	float a = 0.0f, b = 0.0f;
	for (int64_t i = lo + threadIdx.x; i < hi; i += BN_T) {
		const int64_t at = (i / S * C + c) * S + i % S;
		const float v = x[at] - m;
		if (pass == 0) a += v;
		else if (pass == 1) a += v * v;
		else { const float d = dy[at]; a += d; b += d * v; }
	}
	const double sa = bn_block_sum(a);
	const double sb = pass == 2 ? bn_block_sum(b) : 0.0;
	if (threadIdx.x == 0) { part[(int64_t)c * P + p] = sa; if (pass == 2) part2[(int64_t)c * P + p] = sb; }
}

__global__ void bn_finish(const double *part, float *out, int C, int P, double scale)
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c >= C) return;
	double s = 0.0;
	for (int p = 0; p < P; p++) s += part[(int64_t)c * P + p];
	out[c] = (float)(s * scale);
}

__global__ void bn_apply(const float *x, float *y, const float *mean, const float *var, const float *w, const float *b, int C, int64_t S, float eps, int64_t n)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int c = (int)(idx / S % C);
	float v = (x[idx] - mean[c]) * rsqrtf(var[c] + eps);
	if (w) v *= w[c];
	if (b) v += b[c];
	y[idx] = v;
}

/* dx = w rstd (dy - db / M - xhat dw / M), xhat = (x - mean) rstd; dw = sum dy xhat, db = sum dy */
__global__ void bn_apply_grad(const float *dy, const float *x, float *dx, const float *mean, const float *var, const float *w, const float *dw, const float *db, int C, int64_t S, float eps, float inv_m, int64_t n)
{
	const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const int c = (int)(idx / S % C);
	const float r = rsqrtf(var[c] + eps), xh = (x[idx] - mean[c]) * r;
	dx[idx] = (w ? w[c] : 1.0f) * r * (dy[idx] - db[c] * inv_m - xh * dw[c] * inv_m);
}

__global__ void bn_scale_rstd(float *dw, const float *var, float eps, int C)   /* sum dy (x - mean) -> sum dy xhat */
{
	const int c = blockIdx.x * blockDim.x + threadIdx.x;
	if (c < C) dw[c] *= rsqrtf(var[c] + eps);
}

int batch_norm(ggml_backend_cuda_context *ctx, const VisOp &o, const ggml_tensor *t)
{
	cudaStream_t st = ctx->stream();
	const int64_t M = o.N * o.S, n = M * o.C;
	const int P = (int)std::max<int64_t>(1, std::min<int64_t>((M + 4095) / 4096, (2048 + o.C - 1) / o.C));
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at)) return 1;
	double *part = (double *)at[6];
	if (!part) return 1;
	double *part2 = part + o.C * P;
	const dim3 grid((unsigned)o.C, (unsigned)P);
	float *out = (float *)t->data;
	const float *x = (const float *)t->src[1 - (o.kind == VIS_BATCH_NORM)]->data;
	if (o.kind == VIS_BATCH_NORM) {
		float *mean = out + n, *var = mean + o.C;
		bn_partial<<<grid, BN_T, 0, st>>>(x, nullptr, nullptr, part, nullptr, (int)o.C, o.S, M, P, 0);
		bn_finish<<<blocks(o.C), 256, 0, st>>>(part, mean, (int)o.C, P, 1.0 / (double)M);
		bn_partial<<<grid, BN_T, 0, st>>>(x, nullptr, mean, part, nullptr, (int)o.C, o.S, M, P, 1);
		bn_finish<<<blocks(o.C), 256, 0, st>>>(part, var, (int)o.C, P, 1.0 / (double)M);
		bn_apply<<<blocks(n), 256, 0, st>>>(x, out, mean, var, o.weight ? (const float *)t->src[1]->data : nullptr, o.bias ? (const float *)t->src[2]->data : nullptr, (int)o.C, o.S, o.eps, n);
		return 0;
	}
	const float *dy = (const float *)t->src[0]->data, *w = o.weight ? (const float *)t->src[2]->data : nullptr, *mean = (const float *)t->src[3]->data, *var = (const float *)t->src[4]->data;
	float *dw = out + n, *db = dw + o.C;
	bn_partial<<<grid, BN_T, 0, st>>>(x, dy, mean, part, part2, (int)o.C, o.S, M, P, 2);
	bn_finish<<<blocks(o.C), 256, 0, st>>>(part, db, (int)o.C, P, 1.0);
	bn_finish<<<blocks(o.C), 256, 0, st>>>(part2, dw, (int)o.C, P, 1.0);
	bn_scale_rstd<<<blocks(o.C), 256, 0, st>>>(dw, var, o.eps, (int)o.C);
	bn_apply_grad<<<blocks(n), 256, 0, st>>>(dy, x, out, mean, var, w, dw, db, (int)o.C, o.S, o.eps, 1.0f / (float)M, n);
	return 0;
}

/* (compiler 4) the product with its reader's add in cuBLASLt's epilogue, as PyTorch's addmm: a bias [M] added to each column
 * (CUBLASLT_EPILOGUE_BIAS), and/or a value [M, N] added as C (beta 1, C apart from D). The add's pass over the result is gone (read the product and
 * the value, write the sum: 13 of a chess encoder's step, the qkv bias of each layer). The sum is rounded once, where the product's result and the
 * add each rounded. The algorithm cuBLASLt's heuristic gives first, kept per device and shape (a host call per product otherwise); its workspace a
 * part of the op's scratch (MATMUL_LT_WS) */
cublasLtHandle_t blas_lt(int device)
{
	static std::map<int, cublasLtHandle_t> lt;
	std::lock_guard<std::mutex> lk(mu);
	cublasLtHandle_t &h = lt[device];
	if (!h && cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) { h = nullptr; skein_dev_oom_note(); }
	return h;
}
int matmul_lt(ggml_backend_cuda_context *ctx, const VisOp &o, const ggml_tensor *t)
{
	cudaStream_t st = ctx->stream();
	cublasLtHandle_t h = blas_lt(ctx->device);
	if (!h) return 1;
	size_t need[SCRATCH_SLOTS];
	void *at[SCRATCH_SLOTS];
	scratch_need(o, need);
	if (!scratch_parts(ctx->device, need, at) || !at[0]) return 1;
	const cudaDataType et = o.half ? CUDA_R_16BF : CUDA_R_32F;
	const cublasComputeType_t ct = o.half || o.exact ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
	const cublasOperation_t ta = o.mm_ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb = o.mm_tb ? CUBLAS_OP_T : CUBLAS_OP_N;
	struct Lt { cublasLtMatmulDesc_t d = nullptr; cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr; cublasLtMatmulAlgo_t algo; bool ok = false; };
	static std::map<std::vector<int64_t>, Lt> made;
	/* (compiler 4, autocast) out16: the result (and the value added) in BFloat16; the bias Float32 or BFloat16 as it is */
	const bool b16 = o.mm_bias && t->src[o.mm_bias]->type == GGML_TYPE_BF16;
	const cudaDataType ot = o.out16 ? CUDA_R_16BF : CUDA_R_32F;
	const std::vector<int64_t> key{ ctx->device, o.O, o.N, o.C, o.mm_lda, o.mm_ldb, o.mm_ta, o.mm_tb, o.half, o.exact, o.mm_bias != 0, o.mm_acc != 0, o.out16, b16 };
	std::lock_guard<std::mutex> lk(mu);   /* (held to the call: the descriptor's bias pointer is set for it) */
	Lt *l = &made[key];
	{
		if (!l->d) {
			bool ok = cublasLtMatmulDescCreate(&l->d, ct, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatmulDescSetAttribute(l->d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatmulDescSetAttribute(l->d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS;
			const cublasLtEpilogue_t ep = o.mm_bias ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
			ok = ok && cublasLtMatmulDescSetAttribute(l->d, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof ep) == CUBLAS_STATUS_SUCCESS;
			const cudaDataType bt = b16 ? CUDA_R_16BF : CUDA_R_32F;
			if (o.mm_bias) ok = ok && cublasLtMatmulDescSetAttribute(l->d, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof bt) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatrixLayoutCreate(&l->a, et, o.mm_ta ? o.C : o.O, o.mm_ta ? o.O : o.C, o.mm_lda) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatrixLayoutCreate(&l->b, et, o.mm_tb ? o.N : o.C, o.mm_tb ? o.C : o.N, o.mm_ldb) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatrixLayoutCreate(&l->c, ot, o.O, o.N, o.O) == CUBLAS_STATUS_SUCCESS;
			cublasLtMatmulPreference_t pr = nullptr;
			size_t ws = MATMUL_LT_WS;
			ok = ok && cublasLtMatmulPreferenceCreate(&pr) == CUBLAS_STATUS_SUCCESS;
			ok = ok && cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) == CUBLAS_STATUS_SUCCESS;
			cublasLtMatmulHeuristicResult_t hr;
			int found = 0;
			ok = ok && cublasLtMatmulAlgoGetHeuristic(h, l->d, l->a, l->b, l->c, l->c, pr, 1, &hr, &found) == CUBLAS_STATUS_SUCCESS && found > 0;
			if (pr) cublasLtMatmulPreferenceDestroy(pr);
			if (ok) l->algo = hr.algo;
			l->ok = ok;
		}
	}
	if (!l->ok) return 1;
	const float one = 1.0f, zero = 0.0f;
	if (o.mm_bias) {
		const void *bias = t->src[o.mm_bias]->data;
		if (cublasLtMatmulDescSetAttribute(l->d, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof bias) != CUBLAS_STATUS_SUCCESS) return 1;
	}
	const void *c = o.mm_acc ? t->src[o.mm_acc]->data : t->data;
	return cublasLtMatmul(h, l->d, &one, t->src[0]->data, l->a, t->src[1]->data, l->b, o.mm_acc ? &one : &zero, c, l->c, t->data, l->c, &l->algo, at[0], MATMUL_LT_WS, st)
		!= CUBLAS_STATUS_SUCCESS;
}

/* ---- matmul of views (widen round 14): ggml_mul_mat's a^T b with either operand a transposed view, as cuBLAS takes it (op T or N and its leading
 * dimension), where ggml's product needs both with K contiguous: a training step's products of gradients (dW = dy^T x, dx = dy W) copied a
 * transpose of one or both operands first, 905 copies a SmolLM2 step at 4,096 tokens */
int matmul_views(ggml_backend_cuda_context *ctx, const VisOp &o, const ggml_tensor *t)
{
	cudaStream_t st = ctx->stream();
	cublasHandle_t h = blas(ctx->device);
	if (!h || cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	const cudaDataType et = o.half ? CUDA_R_16BF : CUDA_R_32F;
	const cublasComputeType_t ct = o.half || o.exact ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
	const float one = 1.0f, zero = 0.0f;
	if (o.mm_bias || o.mm_acc) return matmul_lt(ctx, o, t);
	if (o.mm_batch > 1)
		return cublasGemmStridedBatchedEx(h, o.mm_ta ? CUBLAS_OP_T : CUBLAS_OP_N, o.mm_tb ? CUBLAS_OP_T : CUBLAS_OP_N, (int)o.O, (int)o.N, (int)o.C, &one, t->src[0]->data, et,
		                                  (int)o.mm_lda, o.mm_sa, t->src[1]->data, et, (int)o.mm_ldb, o.mm_sb, &zero, t->data, o.out16 ? CUDA_R_16BF : CUDA_R_32F, (int)(o.mm_ldc ? o.mm_ldc : o.O),
		                                  o.mm_ldc ? o.mm_sc : o.O * o.N, (int)o.mm_batch, ct, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS;
	return cublasGemmEx(h, o.mm_ta ? CUBLAS_OP_T : CUBLAS_OP_N, o.mm_tb ? CUBLAS_OP_T : CUBLAS_OP_N, (int)o.O, (int)o.N, (int)o.C, &one, t->src[0]->data, et,
	                    (int)o.mm_lda, t->src[1]->data, et, (int)o.mm_ldb, &zero, t->data, o.out16 ? CUDA_R_16BF : CUDA_R_32F, (int)o.O, ct, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS;
}

}   // namespace

/* (widen round 12) the scratch memory an operation asks for: its parts' total in the device's one buffer */
extern "C" int64_t skein_vision_colsum_parts(int64_t n, int64_t c) { return colsum_parts(n, c); }   /* (Tr::sumsq(): VIS_SUMSQ in its order) */
extern "C" size_t skein_vision_scratch_need(const VisOp *op) { size_t need[SCRATCH_SLOTS]; scratch_need(*op, need); return scratch_total(need); }

/* (compiler 4) gdn_slots.cu: rope of ggml's arithmetic, built with ggml's flags */
extern "C" int skein_rope(ggml_backend_t be, const void *x, int x16, float *dst, void *dst16, const int64_t ne[3], const int64_t sx[3], const int64_t sd[3], int n_dims,
                          int64_t nr, const int32_t *pos, float freq_base, float attn_factor, const float *ff, int neox, int forward);

extern "C" int skein_vision_run(ggml_backend_t be, const VisOp *op, const ggml_tensor *t)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	int rc = 1;
	switch (op->kind) {
	case VIS_CONV2D: {
		const float *cx = (const float *)t->src[0]->data, *cb = op->bias ? (const float *)t->src[2]->data : nullptr;
		/* a Float16 weight's kernels round the activation to Float16: each sample is scaled by a power of two first (scale16.cuh), the result
		 * scaled back and the bias added after (a bias in the kernel would be scaled with it) */
		float *sc = nullptr, *xs = nullptr;
		const int64_t per = op->C * op->H * op->W, HW = op->Ho * op->Wo;
		if (op->wtype != VIS_W_BF16) {
			sc = (float *)scratch(ctx->device, 4, (size_t)op->N * 4);
			xs = (float *)scratch(ctx->device, 5, (size_t)(op->N * per) * 4);
			if (!sc || !xs) { rc = 1; break; }
			skein_row_scale32<<<(unsigned)op->N, 1024, 0, ctx->stream()>>>(cx, xs, sc, per);
			cx = xs;
		}
		float *cy = (float *)t->data;
		rc = op->packed ? conv2d_mma(ctx, *op, cx, t->src[1]->data, sc ? nullptr : cb, cy) : conv2d(ctx, *op, cx, t->src[1]->data, sc ? nullptr : cb, cy);
		if (!rc && sc) skein_conv_finish<<<blocks(op->N * op->O * HW), 256, 0, ctx->stream()>>>(cy, sc, cb, (int)op->O, HW, op->N * op->O * HW);
		break;
	}
	case VIS_GROUP_NORM:
		rc = group_norm(ctx, *op, (const float *)t->src[0]->data, op->weight ? (const float *)t->src[1]->data : nullptr, op->bias ? (const float *)t->src[2]->data : nullptr, (float *)t->data);
		break;
	case VIS_LAYER_NORM_GRAD: {
		const int64_t rows = op->N;
		const int D = (int)op->D, P = (int)((rows + LNG_ROWS - 1) / LNG_ROWS);
		size_t need[SCRATCH_SLOTS];
		void *at[SCRATCH_SLOTS];
		scratch_need(*op, need);
		if (!scratch_parts(ctx->device, need, at) || !at[1] || !at[2]) { rc = 1; break; }
		float *dx = (float *)t->data, *dw = dx + rows * D, *db = dw + D, *stats = (float *)at[2];
		const float *dy = (const float *)t->src[0]->data, *x = (const float *)t->src[1]->data, *w = (const float *)t->src[2]->data;
		cudaStream_t st = ctx->stream();
		const unsigned rb = (unsigned)((rows + 3) / 4);
		const void *ad = op->epi_add ? t->src[op->epi_add]->data : nullptr;
		if (D <= 128) vis_ln_grad_rows<4><<<rb, 128, 0, st>>>(dy, x, w, dx, stats, D, rows, op->eps, ad, op->epi16);
		else if (D <= 256) vis_ln_grad_rows<8><<<rb, 128, 0, st>>>(dy, x, w, dx, stats, D, rows, op->eps, ad, op->epi16);
		else if (D <= 512) vis_ln_grad_rows<16><<<rb, 128, 0, st>>>(dy, x, w, dx, stats, D, rows, op->eps, ad, op->epi16);
		else if (D <= 1024) vis_ln_grad_rows<32><<<rb, 128, 0, st>>>(dy, x, w, dx, stats, D, rows, op->eps, ad, op->epi16);
		else vis_ln_grad_rows<0><<<rb, 128, 0, st>>>(dy, x, w, dx, stats, D, rows, op->eps, ad, op->epi16);
		vis_ln_grad_cols<<<dim3((unsigned)((D + 255) / 256), (unsigned)P), 256, 0, st>>>(dy, x, stats, (float *)at[1], D, rows);
		vis_ln_grad_finish<<<(unsigned)((2 * D + 31) / 32), 256, 0, st>>>((const float *)at[1], dw, db, D, P);
		rc = 0;
		break;
	}
	case VIS_RMS_DW: {   /* srcs dy, x [rows][D]; the result [dw | D unused] */
		const int64_t rows = op->N;
		const int D = (int)op->D, P = (int)((rows + LNG_ROWS - 1) / LNG_ROWS);
		size_t need[SCRATCH_SLOTS];
		void *at[SCRATCH_SLOTS];
		scratch_need(*op, need);
		if (!scratch_parts(ctx->device, need, at) || !at[1] || !at[2]) { rc = 1; break; }
		float *dw = (float *)t->data, *stats = (float *)at[2];
		cudaStream_t st = ctx->stream();
		vis_rms_dw_rows<<<(unsigned)((rows + 3) / 4), 128, 0, st>>>(t->src[1]->data, op->io16 & 2, stats, D, rows, op->eps);
		vis_rms_dw_cols<<<dim3((unsigned)((D + 255) / 256), (unsigned)P), 256, 0, st>>>(t->src[0]->data, t->src[1]->data, op->io16, stats, (float *)at[1], D, rows);
		vis_ln_grad_finish<<<(unsigned)((2 * D + 31) / 32), 256, 0, st>>>((const float *)at[1], dw, dw + D, D, P);
		rc = 0;
		break;
	}
	case VIS_GELU_GRAD:
		if (op->filled) { rc = 0; break; }   /* (the column sum of its result runs its pass: fuse_gelu_colsum()) */
		vis_gelu_grad<<<blocks((op->N + 3) / 4), 256, 0, ctx->stream()>>>(t->src[0]->data, t->src[1]->data, t->data, op->N, op->tanh_form, op->io16,
			al4(t->src[0]->data, op->io16 & 1) && al4(t->src[1]->data, op->io16 & 2) && al4(t->data, op->io16 & 4));
		rc = 0;
		break;
	case VIS_LAYER_NORM: {
		const int64_t rows = op->N;
		const float *x = (const float *)t->src[0]->data, *w = op->weight ? (const float *)t->src[1]->data : nullptr, *b = op->bias ? (const float *)t->src[2]->data : nullptr;
		const unsigned nb = (unsigned)((rows + 3) / 4);
		float *y = (float *)t->data;
		nv_bfloat16 *y16 = op->y16_src ? (nv_bfloat16 *)t->src[op->y16_src]->data : nullptr;   /* (compiler 4: the products' copy too; D <= 1280) */
		const int D = (int)op->D;
		if (D <= 320) vis_layer_norm_kept<10><<<nb, 128, 0, ctx->stream()>>>(x, y, w, b, D, rows, op->eps, y16, op->y16_only);
		else if (D <= 640) vis_layer_norm_kept<20><<<nb, 128, 0, ctx->stream()>>>(x, y, w, b, D, rows, op->eps, y16, op->y16_only);
		else if (D <= 1280) vis_layer_norm_kept<40><<<nb, 128, 0, ctx->stream()>>>(x, y, w, b, D, rows, op->eps, y16, op->y16_only);
		else vis_layer_norm<<<nb, 128, 0, ctx->stream()>>>(x, y, w, b, D, rows, op->eps);
		rc = 0;
		break;
	}
	case VIS_ATTENTION:
		rc = attention(ctx, *op, (const float *)t->src[0]->data, (const float *)t->src[1]->data, (const float *)t->src[2]->data, (float *)t->data,
			op->attn_lse ? (float *)t->src[3]->data : nullptr);
		break;
	case VIS_ATTENTION_GRAD:
		rc = attention_grad(ctx, *op, (const float *)t->src[0]->data, (const float *)t->src[1]->data, (const float *)t->src[2]->data, (const float *)t->src[3]->data, (float *)t->data,
			op->ag_fw ? t->src[4]->data : nullptr, op->ag_fw ? (const float *)t->src[5]->data : nullptr);
		break;
	case VIS_CROSS_ENTROPY: case VIS_CROSS_ENTROPY_GRAD:
		rc = cross_entropy(ctx, *op, t);
		break;
	case VIS_ROPE: {
		const bool x16 = op->rope_io16 & 1;
		const char *x = (const char *)t->src[0]->data + op->rope_xoff * (x16 ? 2 : 4);
		const int64_t ne[3] = { t->ne[0], t->ne[1], t->ne[2] };
		const int64_t sd[3] = { (int64_t)(t->nb[1] / 4), (int64_t)(t->nb[2] / 4), (int64_t)(t->nb[3] / 4) };   /* (the result: Float32, contiguous) */
		rc = skein_rope(be, x, x16, op->y16_only ? nullptr : (float *)t->data, op->y16_src ? t->src[op->y16_src]->data : nullptr, ne, op->rope_sx, sd, op->rope_dims, ggml_nrows(t),
		                (const int32_t *)t->src[1]->data, op->rope_base, op->rope_attn, op->rope_ff ? (const float *)t->src[2]->data : nullptr, op->rope_neox, op->rope_fwd);
		break;
	}
	case VIS_BATCH_NORM: case VIS_BATCH_NORM_GRAD:
		rc = batch_norm(ctx, *op, t);
		break;
	case VIS_CONV2D_GRAD: {
		float *r = (float *)t->data;
		rc = conv2d_grad(ctx, *op, (const float *)t->src[0]->data, (const float *)t->src[1]->data, t->src[2]->data, r, r + op->N * op->C * op->H * op->W);
		break;
	}
	case VIS_GEGLU:
		rc = geglu(ctx, *op, (const float *)t->src[0]->data, t->src[1]->data, op->bias ? (const float *)t->src[2]->data : nullptr, (float *)t->data);
		break;
	case VIS_MATMUL:
		rc = matmul_views(ctx, *op, t);
		break;
	case VIS_LINEAR:
		rc = linear(ctx, *op, (const float *)t->src[0]->data, t->src[1]->data, (float *)t->data);
		break;
	case VIS_SUMSQ: {
		rc = 0;
		if (op->filled || op->group.empty()) break;   /* (its group's last node sums it) */
		SqTab a = {};
		a.T = (float *)t->data;
		unsigned na = 0, nf = 0;
		for (size_t q = 0; q < op->group.size(); q++) {
			const VisOp &o = *op->group_ops[q];
			const ggml_tensor *x = op->group[q]->src[o.sq[3] == 0 ? 0 : 1];   /* (the first node makes T: its gradient is its only source) */
			const int k = a.count++;
			a.x[k] = x->data; a.dt[k] = x->type == GGML_TYPE_BF16 ? 1 : x->type == GGML_TYPE_F16 ? 2 : 0;
			a.n[k] = o.sq[0]; a.c[k] = o.sq[1]; a.P[k] = o.sq[2]; a.slot[k] = o.sq[3]; a.csum[k] = o.sq[4]; a.part[k] = o.sq[5];
		}
		/* pass A: the gradients with columns, a block per 128 columns and part */
		SqTab pa = a; pa.count = 0;
		for (int k = 0; k < a.count; k++) if (a.c[k] > 0) {
			const int q = pa.count++;
			pa.x[q] = a.x[k]; pa.dt[q] = a.dt[k]; pa.n[q] = a.n[k]; pa.c[q] = a.c[k]; pa.P[q] = a.P[k]; pa.slot[q] = a.slot[k]; pa.csum[q] = a.csum[k]; pa.part[q] = a.part[k];
			pa.bfirst[q] = na;
			na += (unsigned)(((a.c[k] + 127) / 128) * a.P[k]);
		}
		pa.bfirst[pa.count] = na;
		if (na) mt_sumsq_cols<<<na, 256, 0, ctx->stream()>>>(pa);
		/* pass B: the gradients of several parts */
		SqTab pb = pa; pb.count = 0;
		for (int k = 0; k < pa.count; k++) if (pa.P[k] > 1) {
			const int q = pb.count++;
			pb.c[q] = pa.c[k]; pb.P[q] = pa.P[k]; pb.csum[q] = pa.csum[k]; pb.part[q] = pa.part[k];
			pb.bfirst[q] = nf;
			nf += (unsigned)((pa.c[k] + 255) / 256);
		}
		pb.bfirst[pb.count] = nf;
		if (nf) mt_sumsq_finish<<<nf, 256, 0, ctx->stream()>>>(pb);
		if (a.count) mt_sumsq_rows<<<(unsigned)a.count, 512, 0, ctx->stream()>>>(a);
		if (op->sq_total) mt_sumsq_total<<<1, 1, 0, ctx->stream()>>>(a.T, (int)op->sq[6]);
		break;
	}
	case VIS_COLSUM:
	{
		const int64_t P = colsum_parts(op->N, op->C);
		float *y = (float *)t->data, *part = y;   /* (one part: its sums are the result) */
		if (P > 1) {
			size_t need[SCRATCH_SLOTS];
			void *at[SCRATCH_SLOTS];
			scratch_need(*op, need);
			if (!scratch_parts(ctx->device, need, at) || !at[0]) { rc = 1; break; }
			part = (float *)at[0];
		}
		const bool bf = op->io16 & 1;
		nv_bfloat16 *y16 = !bf && op->y16_src ? (nv_bfloat16 *)t->src[op->y16_src]->data : nullptr;
		const int V = bf ? 8 : 4;
		const bool aligned = op->C % V == 0 && (uintptr_t)t->src[0]->data % 16 == 0 && (uintptr_t)y16 % 8 == 0;
		GeluPro gp = {};
		if (op->gg_dy) gp = { t->src[op->gg_dy]->data, t->src[op->gg_x]->data, op->gg_io16, op->gg_tanh };
		if (op->gg_dy && !(aligned && (uintptr_t)gp.dy % 16 == 0 && (uintptr_t)gp.gx % 16 == 0)) {   /* (not aligned: gelu_grad's own pass first) */
			const int io = op->gg_io16 | (bf ? 4 : 0);
			vis_gelu_grad<<<blocks((op->N * op->C + 3) / 4), 256, 0, ctx->stream()>>>(gp.dy, gp.gx, t->src[0]->data, op->N * op->C, op->gg_tanh, io,
				al4(gp.dy, io & 1) && al4(gp.gx, io & 2) && al4(t->src[0]->data, io & 4));
			gp.dy = nullptr;
		}
		if (aligned) {   /* (16 bytes a lane: aligned rows) */
			const dim3 gv((unsigned)((op->C + 32 * V - 1) / (32 * V)), (unsigned)P);
			if (gp.dy && bf) vis_colsum_v<true, true><<<gv, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, nullptr, gp);
			else if (gp.dy) vis_colsum_v<false, true><<<gv, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, y16, gp);
			else if (bf) vis_colsum_v<true><<<gv, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, nullptr);
			else vis_colsum_v<false><<<gv, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, y16);
		} else {
			const dim3 grid((unsigned)((op->C + 63) / 64), (unsigned)P);
			if (bf) vis_colsum<true><<<grid, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, nullptr);
			else vis_colsum<false><<<grid, 256, 0, ctx->stream()>>>(t->src[0]->data, part, op->N, op->C, P, y16);
		}
		if (P > 1) vis_colsum_finish<<<(unsigned)((op->C + 255) / 256), 256, 0, ctx->stream()>>>(part, y, op->C, P);
		rc = 0;
		break;
	}
	case VIS_TO_BF16: {
		if (op->filled) { rc = 0; break; }   /* (its producer or another reader of the value wrote it: fuse_bf16_casts()) */
		if (!op->group.empty()) {   /* (group_casts(): the group's conversions, this node's too) */
			CastTab a = {};
			unsigned nb = 0;
			for (ggml_tensor *u : op->group) {
				const int k = a.count++;
				a.x[k] = (const float *)u->src[0]->data; a.y[k] = (nv_bfloat16 *)u->data;
				a.n[k] = ggml_nelements(u);
				a.bfirst[k] = nb;
				nb += (unsigned)((a.n[k] + 1023) / 1024);
			}
			a.bfirst[a.count] = nb;
			if (nb) vis_to_bf16_multi<<<nb, 256, 0, ctx->stream()>>>(a);
			rc = 0;
			break;
		}
		const float *x = (const float *)t->src[0]->data;
		const int vec = (uintptr_t)x % 16 == 0 && (uintptr_t)t->data % 8 == 0;
		const int64_t n = op->N, threads = vec ? (n + 3) / 4 : n;
		vis_to_bf16<<<(unsigned)((threads + 255) / 256), 256, 0, ctx->stream()>>>(x, (nv_bfloat16 *)t->data, n, vec);
		rc = 0;
		break;
	}
	case VIS_TO_F32: {
		if (op->filled) { rc = 0; break; }   /* (compiler 4: its only reader reads its source: own_ropes()) */
		const nv_bfloat16 *x = (const nv_bfloat16 *)t->src[0]->data;
		const int vec = (uintptr_t)x % 8 == 0 && (uintptr_t)t->data % 16 == 0;
		const int64_t n = op->N, threads = vec ? (n + 3) / 4 : n;
		vis_to_f32<<<(unsigned)((threads + 255) / 256), 256, 0, ctx->stream()>>>(x, (float *)t->data, n, vec);
		rc = 0;
		break;
	}
	case VIS_ADAMW:
		if (op->filled) { rc = 0; break; }   /* (its group's last node updates it) */
		if (!op->group.empty()) {
			AdamwTab a = {};
			unsigned nb = 0;
			for (ggml_tensor *u : op->group) {
				const int k = a.count++;
				a.p[k] = (float *)u->src[0]->data; a.g[k] = (const float *)u->src[1]->data; a.m[k] = (float *)u->src[2]->data; a.v[k] = (float *)u->src[3]->data;
				a.n[k] = ggml_nelements(u->src[0]);
				a.bfirst[k] = nb;
				nb += (unsigned)((a.n[k] + 1023) / 1024);
			}
			a.bfirst[a.count] = nb;
			a.pr = (const float *)t->src[4]->data;
			if (nb) vis_adamw_multi<<<nb, 256, 0, ctx->stream()>>>(a);
			rc = 0;
			break;
		}
		vis_adamw<<<blocks(op->N), 256, 0, ctx->stream()>>>((const float *)t->src[0]->data, (const float *)t->src[1]->data, (float *)t->src[2]->data, (float *)t->src[3]->data,
			(const float *)t->src[4]->data, (float *)t->data, op->N);
		rc = 0;
		break;
	case VIS_WIDEN:
		if (op->copy) CUDA_CHECK(cudaMemcpyAsync(t->data, t->src[1]->data, ggml_nbytes(t), cudaMemcpyDeviceToDevice, ctx->stream()));
		else vis_widen<<<blocks(op->N), 256, 0, ctx->stream()>>>(t->src[0]->data, t->data, op->N, (int)op->C);
		rc = 0;
		break;
	case VIS_SOFTMAX: {
		SmArgs a = { t->src[0]->data, op->sm_m ? t->src[op->sm_m]->data : nullptr, op->sm_s ? (const float *)t->src[op->sm_s]->data : nullptr, t->data,
			op->y16_src ? (nv_bfloat16 *)t->src[op->y16_src]->data : nullptr, op->N, op->C, op->sm_ne[0], op->sm_ne[1], op->sm_ms[0], op->sm_ms[1], op->sm_ms[2], op->io16, op->sm_m16, op->y16_only, op->sm_st ? (float *)t->src[op->sm_st]->data : nullptr, nullptr, false };
		const unsigned nb = blocks((op->N + 7) / 8 * 256);
		const bool v8 = op->C % 8 == 0 && op->C <= 1024 && al16(a.x) && (!a.m || (al16(a.m) && (op->sm_ms[0] | op->sm_ms[1] | op->sm_ms[2]) % 8 == 0)) && al16(a.y) && (!a.y16 || al16(a.y16));
		const int it = (int)((op->C + 255) / 256);
		if (!v8) vis_softmax<<<nb, 256, 0, ctx->stream()>>>(a);
		else if (it == 1) vis_softmax_v<1><<<nb, 256, 0, ctx->stream()>>>(a);
		else if (it == 2) vis_softmax_v<2><<<nb, 256, 0, ctx->stream()>>>(a);
		else if (it == 3) vis_softmax_v<3><<<nb, 256, 0, ctx->stream()>>>(a);
		else vis_softmax_v<4><<<nb, 256, 0, ctx->stream()>>>(a);
		rc = 0;
		break;
	}
	case VIS_SOFTMAX_GRAD: {
		const void *y = t->src[1]->data, *dy = t->src[0]->data;
		SmArgs a = {};
		a.ne1 = 1; a.ne2 = 1;
		if (op->sm_rec) {
			a.x = y; a.m = op->sm_m ? t->src[op->sm_m]->data : nullptr; a.s = op->sm_s ? (const float *)t->src[op->sm_s]->data : nullptr;
			a.st = (float *)t->src[op->sm_st]->data; a.ne1 = op->sm_ne[0]; a.ne2 = op->sm_ne[1];
			a.ms1 = op->sm_ms[0]; a.ms2 = op->sm_ms[1]; a.ms3 = op->sm_ms[2]; a.m16 = op->sm_m16;
		}
		if (op->sm_os) { a.os = (const float *)t->src[op->sm_os]->data; a.os16 = op->sm_os16; }
		const unsigned nb = blocks((op->N + 7) / 8 * 256);
		const int it = (int)((op->C + 255) / 256);
		const bool v8 = op->C % 8 == 0 && op->C <= 1024 && al16(y) && al16(dy) && al16(t->data) && (!a.m || (al16(a.m) && (a.ms1 | a.ms2 | a.ms3) % 8 == 0));
		if (!v8) vis_softmax_grad<<<nb, 256, 0, ctx->stream()>>>(y, dy, t->data, op->N, op->C, op->io16, a);
		else if (it == 1) vis_softmax_grad_v<1><<<nb, 256, 0, ctx->stream()>>>(y, dy, t->data, op->N, op->C, op->io16, a);
		else if (it == 2) vis_softmax_grad_v<2><<<nb, 256, 0, ctx->stream()>>>(y, dy, t->data, op->N, op->C, op->io16, a);
		else if (it == 3) vis_softmax_grad_v<3><<<nb, 256, 0, ctx->stream()>>>(y, dy, t->data, op->N, op->C, op->io16, a);
		else vis_softmax_grad_v<4><<<nb, 256, 0, ctx->stream()>>>(y, dy, t->data, op->N, op->C, op->io16, a);
		rc = 0;
		break;
	}
	case VIS_VIEW_COPY: {
		const char *s = (const char *)t->src[0]->data;
		const int64_t *ne = op->vc_ne;
		const int es = op->vc_es;
		const int v = 16 / es;   /* (elements a 16-byte load) */
		const bool vec = ne[0] % v == 0 && op->vc_off % v == 0 && op->vc_s[0] % v == 0 && op->vc_s[1] % v == 0 && op->vc_s[2] % v == 0 && al16(s) && al16(t->data);
		const int ch = vec ? v : 1;
		const int64_t n = ne[0] / ch * ne[1] * ne[2] * ne[3];
		vis_view_copy<<<blocks(n), 256, 0, ctx->stream()>>>(s, (char *)t->data, ne[0], ne[1], ne[2], op->vc_s[0], op->vc_s[1], op->vc_s[2], op->vc_off, es, ch, n);
		rc = 0;
		break;
	}
	case VIS_GELU:
		vis_gelu<<<blocks((op->N + 3) / 4), 256, 0, ctx->stream()>>>(t->src[0]->data, t->data, op->N, op->tanh_form, op->io16, al4(t->src[0]->data, op->io16 & 2) && al4(t->data, op->io16 & 4));
		rc = 0;
		break;
	case VIS_ERF:
		vis_erf<<<blocks(op->N), 256, 0, ctx->stream()>>>((const float *)t->src[0]->data, (float *)t->data, op->N);
		rc = 0;
		break;
	case VIS_UPSAMPLE: {
		const int64_t n = op->N * op->C * op->H * op->W * op->scale * op->scale;
		vis_upsample<<<blocks(n), 256, 0, ctx->stream()>>>((const float *)t->src[0]->data, (float *)t->data, op->W, (int)op->scale, n);
		rc = 0;
		break;
	}
	}
	if (rc) return rc;
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
