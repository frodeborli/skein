// SPDX-License-Identifier: MIT OR Apache-2.0
// (compiler 4) cuBLAS's handle and workspace of a ggml-cuda backend, made here with their errors returned. ggml-cuda makes them at the backend's first
// product through cuBLAS (ggml_backend_cuda_context::cublas_handle(), common.cuh) under CUBLAS_CHECK and CUDA_CHECK, which abort the process: on a card
// that was full by then, a run aborted instead of failing for memory. The same steps as cublas_handle() for the stream ggml-cuda runs a graph on
// (stream 0: the others are only used with GGML_CUDA_GRAPH_OPT), in the context's own fields, so that cublas_handle() finds them made.
// The steps are adapted from ggml-cuda's cublas_handle() (llama.cpp at 29b52d398, ggml/src/ggml-cuda/common.cuh, MIT License, Copyright (c) 2023-2026
// The ggml authors), with each failure returned instead of aborting. Listed in THIRD_PARTY_NOTICES.
#include "common.cuh"
#include "dev_oom.h"
#include "ggml-backend-impl.h"

/* 0: the backend's handle and workspace are there (made now or before); 1: no memory for them (nothing is left made) */
extern "C" int skein_cublas_ready(ggml_backend_t be)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	const int d = ctx->device, s = 0;
	if (ctx->cublas_handles[d][s]) return 0;
	ggml_cuda_set_device(d);
	cublasHandle_t h = nullptr;
	if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { cudaGetLastError(); skein_dev_oom_note(); return 1; }
	if (cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH) != CUBLAS_STATUS_SUCCESS || cublasSetStream(h, ctx->stream(d, s)) != CUBLAS_STATUS_SUCCESS) { cublasDestroy(h); return 1; }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2))
	const size_t ws = ctx->cublas_workspace_sizes[d] ? ctx->cublas_workspace_sizes[d] : ggml_cuda_info().devices[d].cc >= GGML_CUDA_CC_HOPPER ? (size_t)32 << 20 : (size_t)4 << 20;
	void *w = nullptr;
	if (skein_dev_malloc(&w, ws) != 0) { cublasDestroy(h); return 1; }
	if (cublasSetWorkspace(h, w, ws) != CUBLAS_STATUS_SUCCESS) { cudaFree(w); cublasDestroy(h); return 1; }
	ctx->cublas_workspace_sizes[d] = ws;
	ctx->cublas_workspaces[d][s] = w;
#endif
	ctx->cublas_handles[d][s] = h;
	return 0;
}

/* (dev_oom.h) the thread's note of a failure for device memory in the plugin's own code */
static thread_local bool dev_oom = false;
extern "C" int skein_dev_malloc(void **p, size_t n)
{
	if (cudaMalloc(p, n) == cudaSuccess) return 0;
	cudaGetLastError();
	*p = nullptr;
	dev_oom = true;
	return 1;
}
extern "C" void skein_dev_oom_note(void) { dev_oom = true; }
extern "C" int skein_dev_oom_take(void) { const bool b = dev_oom; dev_oom = false; return b; }
