// SPDX-License-Identifier: MIT OR Apache-2.0
// (compiler round 1) Generated kernels on ggml-cuda: the PTX libskein compiled from a kernel's Slang (sk_kernel_compile), loaded with the driver
// API into the device's primary context (cudart's: ggml-cuda's), and launched on the backend's stream, in its place among ggml's parts (an own
// node, compute_own_ops) and inside a run's CUDA graph when the run is captured.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include "common.cuh"
#include "ggml-backend-impl.h"

/* the kernel `entry` of the PTX loaded on CUDA device `device`: *fn its function. 0 on success, else err says why */
extern "C" int skein_gen_load(int device, const char *ptx, const char *entry, void **fn, char *err, size_t n)
{
	*fn = nullptr;
	if (cudaSetDevice(device) != cudaSuccess || cudaFree(nullptr) != cudaSuccess) { cudaGetLastError(); snprintf(err, n, "CUDA device %d cannot be used", device); return 1; }   /* (the primary context current) */
	CUmodule m = nullptr;
	char log[4096] = "";
	CUjit_option o[2] = { CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
	void *ov[2] = { log, (void *)(size_t)sizeof log };
	CUresult r = cuModuleLoadDataEx(&m, ptx, 2, o, ov);
	if (r != CUDA_SUCCESS) {
		const char *s = nullptr;
		cuGetErrorString(r, &s);
		snprintf(err, n, "the driver does not load the kernel's PTX: %s %s", s ? s : "?", log);
		return 1;
	}
	CUfunction f = nullptr;
	if (cuModuleGetFunction(&f, m, entry) != CUDA_SUCCESS) { snprintf(err, n, "no function %s in the kernel's PTX", entry); cuModuleUnload(m); return 1; }
	*fn = (void *)f;
	return 0;
}

/* the most shared memory a group of threads may have on CUDA device `device` (bytes), and its compute capability as "sm_XY" */
extern "C" int skein_gen_device(int device, int *shared_max, char *arch, size_t n)
{
	/* (issue #7) kept per device: cudaGetDeviceProperties takes about a millisecond, and a program's 3000 generated kernels asked it for each claim,
	 * three times a new shape (0.75 s of a new prompt length's 1.3 s) */
	static std::mutex mu;
	static std::map<int, std::pair<int, std::string>> known;
	std::lock_guard<std::mutex> lk(mu);
	auto it = known.find(device);
	if (it == known.end()) {
		cudaDeviceProp p;
		if (cudaGetDeviceProperties(&p, device) != cudaSuccess) { cudaGetLastError(); return 1; }
		char a[16];
		snprintf(a, sizeof a, "sm_%d%d", p.major, p.minor);
		it = known.emplace(device, std::make_pair((int)p.sharedMemPerBlock, std::string(a))).first;
	}
	*shared_max = it->second.first;
	snprintf(arch, n, "%s", it->second.second.c_str());
	return 0;
}

/* a launch: grid groups of `threads` threads, the parameters the kernel's pointers (operands, then results) and then its Int32 parameters
 * (the row strides of the operands that take one), on the backend's stream */
extern "C" int skein_gen_launch(ggml_backend_t be, void *fn, unsigned grid, unsigned threads, void *const *ptrs, int nptrs, const int *ints, int nints)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	void *vals[64];
	void *args[128];
	int iv[64];
	if (nptrs > 64 || nints > 64) return 1;
	for (int i = 0; i < nptrs; i++) { vals[i] = ptrs[i]; args[i] = &vals[i]; }
	for (int i = 0; i < nints; i++) { iv[i] = ints[i]; args[nptrs + i] = &iv[i]; }
	CUresult r = cuLaunchKernel((CUfunction)fn, grid, 1, 1, threads, 1, 1, 0, (CUstream)ctx->stream(), args, nullptr);
	return r == CUDA_SUCCESS ? 0 : 1;
}
