// SPDX-License-Identifier: MIT OR Apache-2.0
// The plugin's own CUDA kernels on ggml-cuda's stream: the Q4_K product of marlin_q4k.cuh (what backend.cpp calls, extern "C").
// Built when GGML_LIB_DIR has ggml-cuda (plugins/ggml/CMakeLists.txt), against the same ggml sources: it reads ggml-cuda's backend context.
#include "marlin_q4k.cuh"
#include "ggml-backend-impl.h"
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>

extern "C" {

/* whether the rows [R0, R1) of a Q4_K weight (K columns) are in the kernel's range (|w| <= 256: fp16) */
bool skein_q4k_mma_in_range(const void *w, int64_t K, int64_t R0, int64_t R1)
{
	return q4k_mma_in_range((const block_q4_K *)w, K, R0, R1);
}

/* whether ggml-cuda's backend be runs the kernel: its device has the tensor cores' fp16 mma (compute capability 7.5, Turing, and later) and this
 * build has code for it */
bool skein_q4k_mma_available(ggml_backend_t be)
{
	if (!be || !ggml_backend_is_cuda(be)) return false;
	const int dev = ((ggml_backend_cuda_context *)be->context)->device;
	cudaDeviceProp prop;
	if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major * 10 + prop.minor < 75) { cudaGetLastError(); return false; }
	int cur = 0;
	cudaGetDevice(&cur);
	cudaSetDevice(dev);
	cudaFuncAttributes fa;
	const bool ok = cudaFuncGetAttributes(&fa, q4k_mma_kernel<1, 1, 4, false, 4, true>) == cudaSuccess && fa.binaryVersion >= 75;
	cudaGetLastError();
	cudaSetDevice(cur);
	return ok;
}

/* y[B][N] = x[B][K] W^T on be's stream (not waited for), W the Q4_K weight as ggml holds it (the kernel's ORIG layout: the memory ggml's own
 * products read), K a multiple of 256, N of 128. The geometry, for any
 * device: a block per superblock of K (the K slices summed with atomicAdd) and two row groups; 4 warps (64 rows a group) for up to 8 activation
 * rows, 8 warps (128 rows) for up to 16 or 32 with fp16 sums of a chunk's 64 products (tools/kbench/marlin_q4k.cu, round 32: the best of the
 * geometries tried at both of the 27B's shapes). More than 32 rows: 32 at a time. det: the K slices' sums stored and added in order
 * (q4k_mma_reduce) instead of atomicAdd. The staged activation (fp16, exponents) and the slices' sums: a buffer per device, grown as needed (the
 * stream orders its users). */
int skein_q4k_mma_mul(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t B, bool det)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;   /* device -> buffer, bytes */
	const int64_t nb = K / 256, rows = std::min<int64_t>(B, 32);
	const size_t stage_bytes = ((size_t)(rows * K) * 2 + (size_t)(rows * nb) * 4 + 255) / 256 * 256;
	const size_t need = stage_bytes + (det ? (size_t)(nb * rows * N) * 4 : 0);
	void *buf;
	{
		std::lock_guard<std::mutex> lk(mu);
		auto &e = stage[ctx->device];
		if (e.second < need) {
			/* (round 88) the old buffer is kept, not freed: a CUDA graph of a whole run (run_graph.cu) may have it in its kernels' arguments */
			static std::vector<void *> retired;
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max<size_t>(need, 2 * e.second);
			e = { nullptr, 0 };
			if (cudaMalloc(&e.first, grown) != cudaSuccess) { cudaGetLastError(); return 1; }
			e.second = grown;
		}
		buf = e.first;
	}
	half *xh = (half *)buf;
	int *xe = (int *)((char *)buf + (size_t)(rows * K) * 2);
	float *part = det ? (float *)((char *)buf + stage_bytes) : nullptr;
	const uint4 *q = (const uint4 *)w;
	const int rpt = 2;
	for (int64_t b0 = 0; b0 < B; b0 += 32) {
		const int n = (int)std::min<int64_t>(32, B - b0);
		float *yb = y + b0 * N;
		q4k_mma_stage_x<<<dim3((unsigned)nb, n), 32, 0, st>>>(x + b0 * K, xh, xe, yb, (int)K, (int)N);
		if (n <= 8) {
			dim3 grid((unsigned)nb, (unsigned)((N / 64 + rpt - 1) / rpt));   /* (the ORIG layout: the K slices of a row group first) */
			q4k_mma_kernel<1, 1, 4, false, 4, true><<<grid, dim3(32, 4), q4k_mma_smem<1, true>(), st>>>(q, xh, xe, yb, (int)K, (int)N, n, rpt, part);
		} else {
			dim3 grid((unsigned)nb, (unsigned)((N / 128 + rpt - 1) / rpt));
			if (n <= 16) q4k_mma_kernel<1, 2, 8, true, 2, true><<<grid, dim3(32, 8), q4k_mma_smem<2, true>(), st>>>(q, xh, xe, yb, (int)K, (int)N, n, rpt, part);
			else q4k_mma_kernel<1, 4, 8, true, 2, true><<<grid, dim3(32, 8), q4k_mma_smem<4, true>(), st>>>(q, xh, xe, yb, (int)K, (int)N, n, rpt, part);
		}
		if (det) q4k_mma_reduce<<<(unsigned)((n * N + 255) / 256), 256, 0, st>>>(part, yb, (int)nb, (int)(n * N));
	}
	return cudaGetLastError() == cudaSuccess ? 0 : 2;
}

}
