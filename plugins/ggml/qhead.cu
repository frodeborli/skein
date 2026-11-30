// SPDX-License-Identifier: MIT OR Apache-2.0
// The argmax of a product with a large dense weight (a model's output head: vocabulary x hidden, Float16 or BFloat16) without reading the dense
// weight whole (docs/design/quant-head.md): the product with a 4-bit copy of the weight (the AWQ layout and kernels of qmv_awq.cuh, 4.625 bits a
// weight against 16) gives approximate values; every row whose approximate value is within a bound of the largest is a candidate, and the
// candidates' values are computed again from the dense weight, in Float32. The result is the index of the largest of those: the argmax of the
// dense product unless its row fell outside the bound (a multiple of the quantisation error's standard deviation, `sigmas`), or more rows than
// the candidate buffer holds are inside it (then the approximate argmax stands). Deterministic: every sum in a fixed order.
#include "qmv_awq.cuh"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>
#include <cmath>
#include <cstdio>
#include <cstdlib>

extern "C" {

int skein_awq_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det, int mv_rows, int64_t mmq_from,
                  bool staged, float *const *more_y, const int64_t *more_n, int more);
int skein_argmax(ggml_backend_t be, const float *x, float *out, int64_t n, int64_t rows);

/* the bytes of the 4-bit copy of a dense weight of N rows and K columns: the AWQ layout and, after it, one Float32: the largest row mean of s^2 */
size_t skein_qhead_bytes(int64_t K, int64_t N) { return awq_layout_of(K, N).bytes + 256; }

/* rows [r0, r1) of the layout's Np rows quantised from the dense weight w (Float16 bits, or BFloat16 with bf16) [N][K] into dst: per group of 32
 * values the smallest range that holds them and 0 in 16 steps (s Float16, z the step of 0), each value rounded to its nearest step.
 * Returns the largest of the rows' means of s^2 (the error bound's scale) */
double skein_qhead_quant(const uint16_t *w, int bf16, uint8_t *dst, int64_t K, int64_t N, int64_t r0, int64_t r1)
{
	const awq_layout l = awq_layout_of(K, N);
	const int64_t nb = K / 32;
	std::vector<float> f((size_t)K);
	double worst = 0;
	for (int64_t n = r0; n < r1; n++) {
		uint8_t *qd = dst + l.q_off + (size_t)(n * l.C) * 64;
		uint16_t *sd = (uint16_t *)(dst + l.s_off) + (size_t)(n * l.C) * 4;
		uint16_t *zd = (uint16_t *)(dst + l.z_off) + (size_t)(n * l.C);
		memset(qd, 0, (size_t)l.C * 64); memset(sd, 0, (size_t)l.C * 8); memset(zd, 0, (size_t)l.C * 2);
		if (n >= N) continue;
		if (bf16) ggml_bf16_to_fp32_row((const ggml_bf16_t *)(w + (size_t)n * K), f.data(), K);
		else ggml_fp16_to_fp32_row((const ggml_fp16_t *)(w + (size_t)n * K), f.data(), K);
		double s2 = 0;
		for (int64_t b = 0; b < nb; b++) {
			const float *g = f.data() + b * 32;
			float lo = 0, hi = 0;
			for (int j = 0; j < 32; j++) { lo = std::min(lo, g[j]); hi = std::max(hi, g[j]); }
			const ggml_fp16_t sh = ggml_fp32_to_fp16((hi - lo) / 15.0f);
			const float s = ggml_fp16_to_fp32(sh);
			if (!(s > 0) || !std::isfinite(s)) continue;   /* (a group of zeros, or of values no Float16 step holds: zeros) */
			const int z = std::min(15, std::max(0, (int)lrintf(-lo / s)));
			const int64_t c = b / 4, G = b % 4;
			memcpy(&sd[c * 4 + G], &sh, 2);
			zd[c] |= (uint16_t)(z << (4 * G));
			s2 += (double)s * s;
			for (int t = 0; t < 4; t++) {
				uint32_t word = 0;
				for (int v = 0; v < 8; v++) {
					const uint32_t q = (uint32_t)std::min(15, std::max(0, (int)lrintf(g[8 * t + v] / s) + z));
					word |= q << (4 * (v / 2) + 16 * (v % 2));
				}
				memcpy(qd + c * 64 + 16 * t + 4 * G, &word, 4);
			}
		}
		worst = std::max(worst, s2 / (double)nb);
	}
	return worst;
}

}

#define QHEAD_CAP 1024   /* candidates a row */

// counters of a device (always kept; SKEIN_QHEAD_STATS=1 prints them at exit): rows, rows whose result is not the approximate argmax, candidates,
// rows with more candidates than QHEAD_CAP, the most candidates of a row; under SKEIN_QHEAD_CHECK=1 the rows checked against the argmax of every
// row's dense value, and those that differ
struct qhead_counts { unsigned long long rows, changed, cands, over, checked, missed; unsigned int most, pad; };

// per row: the bound below the largest approximate value (thr), no candidates yet
static __global__ void qhead_thr(const float *__restrict__ x, const float *__restrict__ y, const float *__restrict__ am, const float *__restrict__ s2max, float *thr, int *cnt,
                                 const int K, const int N, const int rows, const float sigmas)
{
	const int row = blockIdx.x;
	const float *xr = x + (size_t)row * K;
	float t = 0.0f;
	for (int k = threadIdx.x; k < K; k += blockDim.x) t += xr[k] * xr[k];
	extern __shared__ float sh[];
	t = block_reduce<block_reduce_method::SUM, 256>(t, sh);
	if (threadIdx.x) return;
	const float i0 = am[row];
	cnt[row] = 0;
	// (the error of a value: a sum of K errors uniform in ±s / 2 times x; its variance at most the row's mean s^2 / 12 times |x|^2 when |x|^2
	// spreads over the groups as the mean assumes)
	thr[row] = i0 >= 0.0f && i0 < (float)N ? y[(size_t)row * N + (int)i0] - sigmas * sqrtf(*s2max / 12.0f * t) : INFINITY;
}

// part blockIdx.x of row blockIdx.y: its positions with a value within the bound
static __global__ void qhead_collect(const float *__restrict__ y, const float *__restrict__ thr, int *cnt, int *cand, const int N, const int per)
{
	const int row = blockIdx.y, j1 = min(N, ((int)blockIdx.x + 1) * per);
	const float *yr = y + (size_t)row * N;
	const float t = thr[row];
	for (int j = blockIdx.x * per + threadIdx.x; j < j1; j += blockDim.x) {
		if (yr[j] >= t) {
			const int at = atomicAdd(&cnt[row], 1);
			if (at < QHEAD_CAP) cand[(size_t)row * QHEAD_CAP + at] = j;
		}
	}
}

// candidate blockIdx.x of row blockIdx.y: its value from the dense weight (Float16 or BFloat16 bits), summed in Float32 in a fixed order
template <bool bf16>
static __global__ void qhead_exact(const uint16_t *__restrict__ w, const float *__restrict__ x, const int *__restrict__ cnt, const int *__restrict__ cand, float *score, const int K)
{
	const int row = blockIdx.y, c = blockIdx.x;
	if (c >= cnt[row]) return;
	const uint16_t *wr = w + (size_t)cand[(size_t)row * QHEAD_CAP + c] * K;
	const float *xr = x + (size_t)row * K;
	float t = 0.0f;
	for (int k = threadIdx.x; k < K; k += blockDim.x) {
		float wv;
		if (bf16) { const unsigned int u = (unsigned int)wr[k] << 16; memcpy(&wv, &u, 4); }
		else wv = __half2float(__ushort_as_half(wr[k]));
		t += wv * xr[k];
	}
	extern __shared__ float sh[];
	t = block_reduce<block_reduce_method::SUM, 128>(t, sh);
	if (threadIdx.x == 0) score[(size_t)row * QHEAD_CAP + c] = t;
}

// per row: the candidate of the largest dense value (the lowest index among equal ones) is the result, when the candidates all fit
static __global__ void qhead_pick(const int *__restrict__ cnt, const int *__restrict__ cand, const float *__restrict__ score, float *am, qhead_counts *st)
{
	const int row = blockIdx.x, n = cnt[row];
	__shared__ float bv[32];
	__shared__ int bi[32];
	float v = -INFINITY;
	int ix = INT_MAX;
	if (n <= QHEAD_CAP) for (int c = threadIdx.x; c < n; c += blockDim.x) {
		const float s = score[(size_t)row * QHEAD_CAP + c];
		const int j = cand[(size_t)row * QHEAD_CAP + c];
		if (s > v || (s == v && j < ix)) { v = s; ix = j; }
	}
#pragma unroll
	for (int o = 16; o > 0; o >>= 1) {
		const float ov = __shfl_xor_sync(0xffffffff, v, o);
		const int oi = __shfl_xor_sync(0xffffffff, ix, o);
		if (ov > v || (ov == v && oi < ix)) { v = ov; ix = oi; }
	}
	if (threadIdx.x % 32 == 0) { bv[threadIdx.x / 32] = v; bi[threadIdx.x / 32] = ix; }
	__syncthreads();
	if (threadIdx.x) return;
	for (int q = 1; q < (int)blockDim.x / 32; q++) if (bv[q] > v || (bv[q] == v && bi[q] < ix)) { v = bv[q]; ix = bi[q]; }
	atomicAdd(&st->rows, 1ull);
	atomicAdd(&st->cands, (unsigned long long)n);
	atomicMax(&st->most, (unsigned int)n);
	if (n > QHEAD_CAP) atomicAdd(&st->over, 1ull);
	if (ix != INT_MAX && (float)ix != am[row]) { am[row] = (float)ix; atomicAdd(&st->changed, 1ull); }
}

// (SKEIN_QHEAD_CHECK) row blockIdx.x of the weight for activation row blockIdx.y: its dense value, as qhead_exact sums it
template <bool bf16>
static __global__ void qhead_dense(const uint16_t *__restrict__ w, const float *__restrict__ x, float *y, const int K, const int N)
{
	const uint16_t *wr = w + (size_t)blockIdx.x * K;
	const float *xr = x + (size_t)blockIdx.y * K;
	float t = 0.0f;
	for (int k = threadIdx.x; k < K; k += blockDim.x) {
		float wv;
		if (bf16) { const unsigned int u = (unsigned int)wr[k] << 16; memcpy(&wv, &u, 4); }
		else wv = __half2float(__ushort_as_half(wr[k]));
		t += wv * xr[k];
	}
	extern __shared__ float sh[];
	t = block_reduce<block_reduce_method::SUM, 128>(t, sh);
	if (threadIdx.x == 0) y[(size_t)blockIdx.y * N + blockIdx.x] = t;
}
static __global__ void qhead_compare(const float *__restrict__ want, const float *__restrict__ got, const int rows, qhead_counts *st)
{
	if (threadIdx.x) return;
	for (int r = 0; r < rows; r++) { atomicAdd(&st->checked, 1ull); if (want[r] != got[r]) atomicAdd(&st->missed, 1ull); }
}

namespace {
struct qhead_dev { void *buf = nullptr; size_t bytes = 0; qhead_counts *st = nullptr; };
std::mutex qhead_mu;
std::map<int, qhead_dev> qhead_devs;
bool qhead_check = false;
void qhead_print()
{
	for (auto &e : qhead_devs) {
		qhead_counts c{};
		if (!e.second.st || cudaSetDevice(e.first) != cudaSuccess || cudaMemcpy(&c, e.second.st, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) continue;
		fprintf(stderr, "qhead cuda:%d rows %llu, corrected by the dense weight %llu, candidates a row %.2f (most %u), rows over the buffer %llu", e.first, c.rows, c.changed,
		        c.rows ? (double)c.cands / (double)c.rows : 0.0, c.most, c.over);
		if (c.checked) fprintf(stderr, ", checked against every row's dense value %llu, of which differ %llu", c.checked, c.missed);
		fprintf(stderr, "\n");
	}
}
}

extern "C" {

/* out [3][rows] as skein_argmax's of y = x W^T (x [rows][K] Float32, W [N][K]), W read as its 4-bit copy wq (skein_qhead_quant) and, for the
 * candidates, as the dense weight wf (Float16 bits, or BFloat16 with bf16): see the head of this file. On be's stream, not waited for. The
 * buffers per device grow as needed and are never freed (a CUDA graph of the run may hold them) */
int skein_qhead_argmax(ggml_backend_t be, const void *wq, const void *wf, int bf16, const float *x, float *out, int64_t K, int64_t N, int64_t rows, float sigmas)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const size_t yb = ((size_t)(rows * N) * 4 + 255) / 256 * 256, rb = ((size_t)rows * 4 + 255) / 256 * 256, cb = (size_t)rows * QHEAD_CAP * 4;
	const size_t need = yb + 2 * rb + 2 * cb;
	qhead_dev d;
	bool check;
	{
		std::lock_guard<std::mutex> lk(qhead_mu);
		static bool at_exit = false;
		if (!at_exit) {
			at_exit = true;
			const char *e = getenv("SKEIN_QHEAD_STATS"), *c = getenv("SKEIN_QHEAD_CHECK");
			qhead_check = c && *c && *c != '0';
			if ((e && *e && *e != '0') || qhead_check) atexit(qhead_print);
		}
		check = qhead_check;
		qhead_dev &e = qhead_devs[ctx->device];
		if (!e.st) {
			if (cudaMalloc((void **)&e.st, sizeof(qhead_counts)) != cudaSuccess) { cudaGetLastError(); e.st = nullptr; return 1; }
			cudaMemset(e.st, 0, sizeof(qhead_counts));
		}
		if (e.bytes < need) {
			static std::vector<void *> retired;
			if (e.buf) retired.push_back(e.buf);
			e.buf = nullptr; e.bytes = 0;
			if (cudaMalloc(&e.buf, need) != cudaSuccess) { cudaGetLastError(); e.buf = nullptr; return 1; }
			e.bytes = need;
		}
		d = e;
	}
	float *y = (float *)d.buf, *thr = (float *)((char *)d.buf + yb), *score = (float *)((char *)d.buf + yb + 2 * rb);
	int *cnt = (int *)((char *)d.buf + yb + rb), *cand = (int *)((char *)d.buf + yb + 2 * rb + cb);
	if (int e = skein_awq_mul(be, wq, x, y, K, N, rows, false, 4, 0, false, nullptr, nullptr, 0)) return e;
	if (skein_argmax(be, y, out, N, rows) != 0) return 1;
	const float *s2max = (const float *)((const char *)wq + awq_layout_of(K, N).bytes);
	qhead_thr<<<(unsigned)rows, 256, 32 * sizeof(float), st>>>(x, y, out, s2max, thr, cnt, (int)K, (int)N, (int)rows, sigmas);
	const int sms = ggml_cuda_info().devices[ctx->device].nsm;
	const int P = (int)std::min<int64_t>(std::max<int64_t>(1, 2 * sms / std::max<int64_t>(rows, 1)), std::max<int64_t>(1, N / 4096)), per = (int)((N + P - 1) / P);
	qhead_collect<<<dim3((unsigned)P, (unsigned)rows), 256, 0, st>>>(y, thr, cnt, cand, (int)N, per);
	if (bf16) qhead_exact<true><<<dim3(QHEAD_CAP, (unsigned)rows), 128, 32 * sizeof(float), st>>>((const uint16_t *)wf, x, cnt, cand, score, (int)K);
	else qhead_exact<false><<<dim3(QHEAD_CAP, (unsigned)rows), 128, 32 * sizeof(float), st>>>((const uint16_t *)wf, x, cnt, cand, score, (int)K);
	qhead_pick<<<(unsigned)rows, 256, 0, st>>>(cnt, cand, score, out, d.st);
	if (check) {   /* SKEIN_QHEAD_CHECK=1: every row's dense value (over the approximate ones), their argmax (in the candidates' room: QHEAD_CAP >= 3) against the result: counted, not corrected */
			if (bf16) qhead_dense<true><<<dim3((unsigned)N, (unsigned)rows), 128, 32 * sizeof(float), st>>>((const uint16_t *)wf, x, y, (int)K, (int)N);
		else qhead_dense<false><<<dim3((unsigned)N, (unsigned)rows), 128, 32 * sizeof(float), st>>>((const uint16_t *)wf, x, y, (int)K, (int)N);
		if (skein_argmax(be, y, (float *)cand, N, rows) != 0) return 1;
		qhead_compare<<<1, 32, 0, st>>>((const float *)cand, out, (int)rows, d.st);
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}
