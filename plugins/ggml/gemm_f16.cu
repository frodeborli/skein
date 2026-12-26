// SPDX-License-Identifier: MIT OR Apache-2.0
// A Float16 weight times a Float32 activation of many rows as one tensor-core product: the activation rounded to Float16, the products summed in
// Float32 (cublasGemmEx, CUBLAS_COMPUTE_32F). ggml-cuda has no such product on Ampere: at Float32 precision it converts the weight to Float32 (or the
// plugin splits the rows into parts of 16 for its own kernels), at Float16 precision cuBLAS sums in Float16. Round 87.
#include "dev_oom.h"
#include "common.cuh"
#include "ggml-backend-impl.h"
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>
#include "scale16.cuh"

/* y [N, M] (Float32) = w [K, N] (Float16, K contiguous) times x [K, M] (Float32), on the backend's stream, not waited for. 0 on success */
extern "C" int skein_gemm_f16(ggml_backend_t be, const void *w, const float *x, float *y, int64_t K, int64_t N, int64_t M)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	cudaStream_t st = ctx->stream();
	/* the rounded activation: a buffer per device, grown as needed (the stream orders its users), and a cuBLAS handle per device of the plugin's own
	 * (ggml's context keeps its pools and handles in members whose layout is its build's: marlin.cu's way) */
	static std::mutex mu;
	static std::map<int, std::pair<void *, size_t>> stage;
	static std::map<int, cublasHandle_t> handles;
	const int64_t n = K * M;
	half *xh;
	cublasHandle_t h;
	{
		std::lock_guard<std::mutex> lk(mu);
		auto &e = stage[ctx->device];
		if (e.second < (size_t)n * 2 + 16 + (size_t)M * 4) {   /* (the rounded rows, then each row's scale) */
			/* (round 88) the old buffer is kept, not freed: a CUDA graph of a whole run (run_graph.cu) may have it in its kernels' arguments */
			static std::vector<void *> retired;
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max<size_t>((size_t)n * 2 + 16 + (size_t)M * 4, 2 * e.second);
			e = { nullptr, 0 };
			if (skein_dev_malloc((void **)&e.first, grown) != 0) { return 1; }
			e.second = grown;
		}
		xh = (half *)e.first;
		cublasHandle_t &hd = handles[ctx->device];
		if (!hd && cublasCreate(&hd) != CUBLAS_STATUS_SUCCESS) { hd = nullptr; skein_dev_oom_note(); return 1; }
		h = hd;
	}
	float *sc = (float *)((char *)xh + (((size_t)n * 2 + 15) & ~(size_t)15));   /* (after the rounded rows, 16-byte aligned) */
	skein_row_scale16<<<(unsigned)M, 256, 0, st>>>(x, xh, sc, K);
	if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	const float one = 1.0f, zero = 0.0f;
	if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &one, w, CUDA_R_16F, (int)K, xh, CUDA_R_16F, (int)K, &zero, y, CUDA_R_32F,
	                 (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
	skein_row_unscale<<<(unsigned)((N * M + 255) / 256), 256, 0, st>>>(y, sc, N, N * M);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

/* (ternary round 7) y [M][N] (Float32) = w [N][K] (wtype: Float16, BFloat16 or Float32) times x [M][K] (Float32), 2 <= M <= 16, on the backend's stream:
 * mv_f16.cuh. 0 on success */
#include "mv_f16.cuh"

static int mv16_sms(int dev)
{
	static std::mutex mu;
	static std::map<int, int> sms;
	std::lock_guard<std::mutex> lk(mu);
	auto it = sms.find(dev);
	if (it == sms.end()) {
		int v = 0;
		if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) { cudaGetLastError(); v = 1; }
		it = sms.emplace(dev, std::max(1, v)).first;
	}
	return it->second;
}

/* whether the product is the plugin's: where ggml-cuda's tile kernel (32 weight rows a block at up to 16 activation rows) has fewer blocks than
 * the device has SMs */
extern "C" bool skein_mv16_takes(ggml_backend_t be, int64_t K, int64_t N, int64_t M)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	return M >= 2 && M <= 16 && K % 8 == 0 && (N + 31) / 32 < mv16_sms(ctx->device);
}

extern "C" int skein_mv16(ggml_backend_t be, const void *w, int wtype, const float *x, float *y, int64_t K, int64_t N, int64_t M)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	const int S = skein_mv16_slices((int)K, (int)N, mv16_sms(ctx->device));
	float *part = nullptr;
	if (S > 1) {   /* the slices' sums: a buffer per device, grown as needed, never freed (a CUDA graph of the run may hold it) */
		static std::mutex mu;
		static std::map<int, std::pair<void *, size_t>> parts;
		static std::vector<void *> retired;
		const size_t need = (size_t)S * M * N * 4;
		std::lock_guard<std::mutex> lk(mu);
		auto &e = parts[ctx->device];
		if (e.second < need) {
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max(need, 2 * e.second);
			e = { nullptr, 0 };
			if (skein_dev_malloc((void **)&e.first, grown) != 0) { return 1; }
			e.second = grown;
		}
		part = (float *)e.first;
	}
	if (wtype == GGML_TYPE_BF16) skein_mv16((const __nv_bfloat16 *)w, x, y, part, (int)K, (int)N, (int)M, S, ctx->stream());
	else if (wtype == GGML_TYPE_F32) skein_mv16((const float *)w, x, y, part, (int)K, (int)N, (int)M, S, ctx->stream());
	else skein_mv16((const half *)w, x, y, part, (int)K, (int)N, (int)M, S, ctx->stream());
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
