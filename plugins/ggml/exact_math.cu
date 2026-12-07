// SPDX-License-Identifier: MIT OR Apache-2.0
// (ternary round 4) Transcendental functions of Float32 to Float32's accuracy, for devices whose ggml kernel is an approximation. Compiled without
// -use_fast_math (unlike gdn_slots.cu): CUDA 13's nvcc makes tanhf the tanh.approx.f32 instruction under -use_fast_math (2^-11 relative error, PTX
// ISA), which ggml-cuda is built with; CUDA 12's did not. tanhf here is CUDA's libdevice tanhf, within 2 ulp.
#include "common.cuh"
#include "ggml-backend-impl.h"
#include "pdl.cuh"

static __global__ void skein_tanh_kernel(const float *x, float *y, const int64_t n)
{
	ggml_cuda_pdl_sync();
	const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i < n) y[i] = tanhf(x[i]);
}

/* y = tanh(x), n contiguous Float32 values, on the backend's stream. 0 on success */
extern "C" int skein_tanh(ggml_backend_t be, const float *x, float *y, int64_t n)
{
	ggml_backend_cuda_context *ctx = (ggml_backend_cuda_context *)be->context;
	ggml_cuda_set_device(ctx->device);
	if (n > 0) skein_launch(skein_tanh_kernel, (unsigned)((n + 255) / 256), 256, 0, ctx->stream(), x, y, n);
	return cudaGetLastError() == cudaSuccess ? 0 : 1;
}
