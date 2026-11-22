// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's own AWQ product (qmv_awq.cuh, docs/design/quant-matvec.md) on ggml-cuda's stream: what backend.cpp calls, extern "C".
#include "qmv_awq.cuh"
#include "ggml-backend-impl.h"
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>

extern "C" {

/* the bytes of the device copy of an AWQ weight of N rows and K columns (qmv_awq.cuh's layout) */
size_t skein_awq_bytes(int64_t K, int64_t N) { return awq_layout_of(K, N).bytes; }

/* rows [r0, r1) of the device copy (of Np rows: N rounded up to 16) written into dst; see awq_repack */
void skein_awq_repack(const uint8_t *qb, const uint16_t *sb, const uint8_t *zb, uint8_t *dst, int64_t K, int64_t N, int64_t r0, int64_t r1)
{
	awq_repack(awq_layout_of(K, N), qb, sb, zb, dst, r0, r1);
}

/* the padded rows of the device copy (Np) */
int64_t skein_awq_rows(int64_t K, int64_t N) { return awq_layout_of(K, N).Np; }

/* y[B][N] = x[B][K] W^T on be's stream (not waited for), W the device copy. Up to mv_rows (at most 4) activation rows: the mat-vec, whose K split
 * (warps a block) follows a rule of the shape and the device's SM count: about four 128-column chunks a quad, and at least 16 warps an SM
 * (docs/design/quant-matvec.md: the round-91 sweep); more rows: the tensor-core kernel (SL 2, two row groups a block), 16 at a time. det: the
 * tensor-core kernel's K slices added in order (the mat-vec is always deterministic). The staged activation and the slices' sums: a buffer per
 * device, grown as needed and never freed (a CUDA graph of the run may hold it). */
int skein_awq_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det, int mv_rows)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const awq_layout L = awq_layout_of(K, N);
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;
	static std::map<int, int> sms;
	const int SL = 2, rpt = 2, W = 4, S = (int)((L.C + SL - 1) / SL);
	const int64_t rows = std::min<int64_t>(B, 16);
	const size_t xh_bytes = ((size_t)(rows * L.C * 128) * 2 + 255) / 256 * 256, xe_bytes = ((size_t)(rows * S) * 4 + 255) / 256 * 256;
	const size_t need = xh_bytes + xe_bytes + (det ? (size_t)S * rows * N * 4 : 0);
	void *buf;
	int nsm;
	{
		std::lock_guard<std::mutex> lk(mu);
		auto &e = stage[ctx->device];
		if (e.second < need) {
			static std::vector<void *> retired;
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max<size_t>(need, 2 * e.second);
			e = { nullptr, 0 };
			if (cudaMalloc(&e.first, grown) != cudaSuccess) { cudaGetLastError(); return 1; }
			e.second = grown;
		}
		buf = e.first;
		auto it = sms.find(ctx->device);
		if (it == sms.end()) {
			int v = 0;
			if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, ctx->device) != cudaSuccess) { cudaGetLastError(); v = 1; }
			it = sms.emplace(ctx->device, std::max(1, v)).first;
		}
		nsm = it->second;
	}
	half *xh = (half *)buf;
	int *xe = (int *)((char *)buf + xh_bytes);
	float *part = det ? (float *)((char *)buf + xh_bytes + xe_bytes) : nullptr;
	const uint8_t *wd = (const uint8_t *)w;
	for (int64_t b0 = 0; b0 < B; b0 += 16) {
		const int n = (int)std::min<int64_t>(16, B - b0);
		const float *xb = x + b0 * K;
		float *yb = y + b0 * N;
		if (n <= std::min(mv_rows, 4)) {
			constexpr int R = 2;
			const int64_t by_chunks = (L.C + 16) / 32, by_sms = (16 * (int64_t)nsm * R + L.Np - 1) / L.Np;
			const int ks = (int)std::min<int64_t>(8, std::max<int64_t>(1, std::max(by_chunks, by_sms)));
			dim3 grid((unsigned)(L.Np / R)), blk(32, ks);
			if (n == 1) awq_mv_kernel<1, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else if (n == 2) awq_mv_kernel<2, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else if (n == 3) awq_mv_kernel<3, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else awq_mv_kernel<4, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			continue;
		}
		awq_stage_x<<<dim3(S, n), 32 * SL, 0, st>>>(xb, xh, xe, yb, (int)K, (int)N, (int)L.C, SL);
		dim3 grid(S, (unsigned)((L.Np / 16 + W * rpt - 1) / (W * rpt))), blk(32, W);
		if (n <= 8) awq_mma_kernel<1, 4><<<grid, blk, awq_mma_smem(1, SL), st>>>(wd, xh, xe, yb, (int)K, (int)N, (int)L.C, (int)L.Np, n, SL, rpt, part);
		else awq_mma_kernel<2, 4><<<grid, blk, awq_mma_smem(2, SL), st>>>(wd, xh, xe, yb, (int)K, (int)N, (int)L.C, (int)L.Np, n, SL, rpt, part);
		if (det) awq_mma_reduce<<<(unsigned)((n * N + 255) / 256), 256, 0, st>>>(part, yb, S, (int)(n * N));
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}
