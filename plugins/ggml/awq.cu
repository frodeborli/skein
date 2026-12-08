// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's own AWQ product (qmv_awq.cuh, docs/design/quant-matvec.md) on ggml-cuda's stream: what backend.cpp calls, extern "C".
#include "qmv_awq.cuh"
#include "ggml-backend-impl.h"
#include "mmq.cuh"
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

/* rows [r0, r1) of a part of a joined weight (N rows in all): the part's row n is the device copy's row off + n (ternary round 8) */
void skein_awq_repack_part(const uint8_t *qb, const uint16_t *sb, const uint8_t *zb, uint8_t *dst, int64_t K, int64_t N, int64_t off, int64_t r0, int64_t r1)
{
	awq_repack(awq_layout_of(K, N), qb, sb, zb, dst, r0, r1, off);
}

/* the padded rows of the device copy (Np) */
int64_t skein_awq_rows(int64_t K, int64_t N) { return awq_layout_of(K, N).Np; }

/* y[B][N] = x[B][K] W^T on be's stream (not waited for), W the device copy. Up to mv_rows (at most 4) activation rows: the mat-vec, whose K split
 * (warps a block) follows a rule of the shape and the device's SM count: about four 128-column chunks a quad, at least 16 warps an SM, odd from 3
 * (docs/design/quant-matvec.md: the round-91 sweep); more rows: the tensor-core kernel (SL 2, two row groups a block), 16 at a time. det: the
 * tensor-core kernel's K slices added in order (the mat-vec is always deterministic). mmq_from > 0: from that many rows (prefill) the weight is
 * written out as ggml's Q5_0 blocks (exact: awq_to_q5_0) and multiplied by ggml's MMQ, the activation quantised to Q8_1 by it (what numerics
 * 'mixed' allows; ggml's integer tensor cores, about twice the Float16 ones). The staged activation, the slices' sums and the Q5_0 copy: buffers
 * per device, grown as needed and never freed (a CUDA graph of the run may hold them). (Round 93) Products of one activation: the first stages it
 * once and zeroes the outputs of the `more` products after it (more_y, more_n: theirs, up to 3); those come with staged (the staging there, their
 * outputs zero). Only the tensor-core path of a single group of up to 16 rows stages; the others ignore both (the same for every product of one
 * activation: they have the same rows and options). */
int skein_awq_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det, int mv_rows, int64_t mmq_from,
                  bool staged, float *const *more_y, const int64_t *more_n, int more)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	const awq_layout L = awq_layout_of(K, N);
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;
	static std::map<int, int> sms;
	const int SL = 2, W = 4, S = (int)((L.C + SL - 1) / SL);
	const int64_t rows = std::min<int64_t>(B, 16);
	const size_t xh_bytes = ((size_t)(rows * L.C * 128) * 2 + 255) / 256 * 256, xe_bytes = ((size_t)(rows * S) * 4 + 255) / 256 * 256;
	int64_t Nmax = N;   /* (the slices' sums of the products after this one go in the same buffer: room for the widest, so that it is not
	                     * moved, and the staging with it, between them) */
	for (int j = 0; j < more && j < 3; j++) Nmax = std::max(Nmax, more_n[j]);
	const size_t need = xh_bytes + xe_bytes + (det ? (size_t)S * rows * Nmax * 4 : 0);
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
			staged = false;   /* (a new buffer: the staging is not in it; staged again, the output zeroed again) */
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
	if (mmq_from > 0 && B >= mmq_from) {
		const int64_t nb = K / 32;
		const size_t q5 = (size_t)(N * nb) * 22, pad = (size_t)(MATRIX_ROW_PADDING / 32) * 22;   /* (MMQ reads the last row up to the padding: zeros) */
		void *qbuf;
		{
			std::lock_guard<std::mutex> lk(mu);
			static std::map<int, std::pair<void *, size_t>> q5s;
			static std::vector<void *> retired;
			auto &e = q5s[ctx->device];
			if (e.second < q5 + pad) {
				if (e.first) retired.push_back(e.first);
				const size_t grown = std::max(q5 + pad, e.second + e.second / 2);
				e = { nullptr, 0 };
				if (cudaMalloc(&e.first, grown) != cudaSuccess) { cudaGetLastError(); return 1; }
				e.second = grown;
			}
			qbuf = e.first;
		}
		if (cudaMemsetAsync((char *)qbuf + q5, 0, pad, st) != cudaSuccess) return 2;
		awq_to_q5_0<<<(unsigned)((N * nb + 255) / 256), 256, 0, st>>>((const uint8_t *)w, (uint8_t *)qbuf, (int)K, (int)N, (int)L.C, (int)L.Np);
		static ggml_backend_buffer weights_buffer = [] { ggml_backend_buffer b{}; b.usage = GGML_BACKEND_BUFFER_USAGE_WEIGHTS; return b; }();
		ggml_tensor a{}, xb{}, d{};
		a.type = GGML_TYPE_Q5_0; a.buffer = &weights_buffer; a.data = qbuf;
		a.ne[0] = K; a.ne[1] = N; a.ne[2] = a.ne[3] = 1;
		a.nb[0] = 22; a.nb[1] = (size_t)nb * 22; a.nb[2] = a.nb[3] = a.nb[1] * N;
		xb.type = GGML_TYPE_F32; xb.data = (void *)x;
		xb.ne[0] = K; xb.ne[1] = B; xb.ne[2] = xb.ne[3] = 1;
		xb.nb[0] = 4; xb.nb[1] = (size_t)K * 4; xb.nb[2] = xb.nb[3] = xb.nb[1] * B;
		d.type = GGML_TYPE_F32; d.data = y;
		d.ne[0] = N; d.ne[1] = B; d.ne[2] = d.ne[3] = 1;
		d.nb[0] = 4; d.nb[1] = (size_t)N * 4; d.nb[2] = d.nb[3] = d.nb[1] * B;
		d.src[0] = &a; d.src[1] = &xb;
		ggml_cuda_mul_mat_q(*ctx, &a, &xb, nullptr, &d);
		return cudaGetLastError() == cudaSuccess ? 0 : 2;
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
			int ks = (int)std::min<int64_t>(8, std::max<int64_t>(1, std::max(by_chunks, by_sms)));
			if (ks > 2 && ks % 2 == 0) ks += ks < 8 ? 1 : -1;   /* (odd: a block's quads then step through K by an odd number of KB, not a power of two; the even ones
			                                    * from 4 were 8-11% slower on 17408 -> 5120 and 13824 -> 5120, round 91, as DRAM channel interleaving would make them) */
			dim3 grid((unsigned)(L.Np / R)), blk(32, ks);
			if (n == 1) awq_mv_kernel<1, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else if (n == 2) awq_mv_kernel<2, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else if (n == 3) awq_mv_kernel<3, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			else awq_mv_kernel<4, R><<<grid, blk, 0, st>>>(wd, xb, yb, (int)K, (int)N, (int)L.C, (int)L.Np);
			continue;
		}
		/* (rows a block: 2 groups of 64; above 8 activation rows 4 where the grid still has 8 blocks an SM, which held 5-12% on the 27B's large
		 * shapes at 16 rows; fewer blocks (1024 rows) lost: round 91's sweep) */
		const int64_t tiles = L.Np / 16;
		const int rpt = n > 8 && (int64_t)S * ((tiles + 4 * W - 1) / (4 * W)) >= 8 * (int64_t)nsm ? 4 : 2;
		const bool share = B <= 16;
		if (!(share && staged)) {
			awq_outs ys{};
			ys.y[0] = yb; ys.N[0] = (int)N; ys.n = 1;
			for (int j = 0; share && j < more && j < 3; j++) { ys.y[ys.n] = more_y[j]; ys.N[ys.n] = (int)more_n[j]; ys.n++; }
			awq_stage_x<<<dim3(S, n), 32 * SL, 0, st>>>(xb, xh, xe, ys, (int)K, (int)L.C, SL);
		}
		dim3 grid(S, (unsigned)((L.Np / 16 + W * rpt - 1) / (W * rpt))), blk(32, W);
		if (n <= 8) awq_mma_kernel<1, 4><<<grid, blk, awq_mma_smem(1, SL), st>>>(wd, xh, xe, yb, (int)K, (int)N, (int)L.C, (int)L.Np, n, SL, rpt, part);
		else awq_mma_kernel<2, 4><<<grid, blk, awq_mma_smem(2, SL), st>>>(wd, xh, xe, yb, (int)K, (int)N, (int)L.C, (int)L.Np, n, SL, rpt, part);
		if (det) awq_mma_reduce<<<(unsigned)((n * N + 255) / 256), 256, 0, st>>>(part, yb, S, (int)(n * N));
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}
