// SPDX-License-Identifier: MIT OR Apache-2.0
// A Float16 weight times a Float32 activation of many rows as one tensor-core product: the activation rounded to Float16, the products summed in
// Float32 (cublasGemmEx, CUBLAS_COMPUTE_32F). ggml-cuda has no such product on Ampere: at Float32 precision it converts the weight to Float32 (or the
// plugin splits the rows into parts of 16 for its own kernels), at Float16 precision cuBLAS sums in Float16. Round 87.
#include "common.cuh"
#include "ggml-backend-impl.h"
#include <vector>
#include <algorithm>
#include <map>
#include <mutex>

static __global__ void skein_f32_to_f16(const float *x, half *y, int64_t n)
{
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = __float2half(x[i]);
}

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
		if (e.second < (size_t)n * 2) {
			/* (round 88) the old buffer is kept, not freed: a CUDA graph of a whole run (run_graph.cu) may have it in its kernels' arguments */
			static std::vector<void *> retired;
			if (e.first) retired.push_back(e.first);
			const size_t grown = std::max<size_t>((size_t)n * 2, 2 * e.second);
			e = { nullptr, 0 };
			if (cudaMalloc(&e.first, grown) != cudaSuccess) { cudaGetLastError(); return 1; }
			e.second = grown;
		}
		xh = (half *)e.first;
		cublasHandle_t &hd = handles[ctx->device];
		if (!hd && cublasCreate(&hd) != CUBLAS_STATUS_SUCCESS) { hd = nullptr; return 1; }
		h = hd;
	}
	skein_f32_to_f16<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, xh, n);
	if (cublasSetStream(h, st) != CUBLAS_STATUS_SUCCESS) return 1;
	const float one = 1.0f, zero = 0.0f;
	if (cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int)N, (int)M, (int)K, &one, w, CUDA_R_16F, (int)K, xh, CUDA_R_16F, (int)K, &zero, y, CUDA_R_32F,
	                 (int)N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) return 1;
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
